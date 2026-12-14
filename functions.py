"""
Dataset-agnostic signal processing, label normalization, and channel selection utilities.
"""

from __future__ import annotations

import random
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy import signal as sp_signal


# =============================================================================
# Reproducibility & Subject-Wise Splitting
# =============================================================================
def set_seed(seed: Optional[int]) -> np.random.Generator:
    """
    Seed Python, NumPy, and PyTorch if seed is not None.
    Returns a NumPy Generator (seeded if seed is given, random entropy otherwise).
    """
    if seed is None:
        return np.random.default_rng()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def split_groups(
    group_ids: Sequence,
    split: Tuple[Union[int, float], Union[int, float], Union[int, float]],
    seed: Optional[int] = None,
) -> Dict[str, List]:
    """
    Split a sequence of group/subject IDs into (train, val, test).

    `split` may be either:
      - Three non-negative ints summing to len(group_ids): exact counts (x, y, z).
      - Three floats summing to ~1.0: proportions (rx, ry, rz).
    """
    ids = list(group_ids)
    n = len(ids)
    if len(split) != 3:
        raise ValueError(f"Expected 3-tuple (train, val, test), got {split}")

    if all(isinstance(v, int) for v in split):
        n_train, n_val, n_test = split
        if n_train + n_val + n_test != n:
            raise ValueError(
                f"Integer split {split} sums to {sum(split)}, expected {n}."
            )
    else:
        total = float(sum(split))
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"Float split {split} must sum to 1.0 (got {total}).")
        n_val = int(round(split[1] * n))
        n_test = int(round(split[2] * n))
        n_train = n - n_val - n_test
        if n_train <= 0:
            raise ValueError(f"Invalid split {split} for n={n} groups.")

    rng = set_seed(seed)
    perm = [ids[i] for i in rng.permutation(n)]

    return {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }


# =============================================================================
# Blockable Label Normalization & Binarization
# =============================================================================
def normalize_labels_per_subject(
    labels: np.ndarray,
    subject_ids: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Z-score continuous ratings independently within each subject.
    Separated from binarization so pooled normalized labels can be inspected/plotted.
    """
    labels = np.asarray(labels, dtype=np.float64)
    subject_ids = np.asarray(subject_ids)
    z = np.empty_like(labels, dtype=np.float64)

    for sid in np.unique(subject_ids):
        mask = subject_ids == sid
        vals = labels[mask]
        mu = np.mean(vals)
        sigma = np.std(vals)
        z[mask] = (vals - mu) / (sigma + eps)

    return z


def binarize_labels(
    values: np.ndarray,
    threshold: float = 0.0,
    dead_zone: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert continuous labels into binary {0, 1} with optional dead-zone exclusion.

    Returns:
        binary: int64 array in {0, 1, -1}, where -1 marks excluded dead-zone trials.
        valid_mask: bool array (True where trial is outside the dead-zone).
    """
    vals = np.asarray(values, dtype=np.float64)
    if dead_zone is not None:
        lo, hi = dead_zone
        valid_mask = (vals <= lo) | (vals >= hi)
    else:
        valid_mask = np.ones(vals.shape, dtype=bool)

    binary = np.full(vals.shape, -1, dtype=np.int64)
    binary[valid_mask] = (vals[valid_mask] > threshold).astype(np.int64)
    return binary, valid_mask


# =============================================================================
# Zero-Phase Butterworth Filtering (Numerically Stable SOS)
# =============================================================================
def butterworth_filter(
    x: np.ndarray,
    fs: float,
    low_hz: Optional[float] = None,
    high_hz: Optional[float] = None,
    order: int = 8,
) -> np.ndarray:
    """
    Apply a zero-phase Butterworth filter along the last axis using second-order
    sections (`sosfiltfilt`), which remains numerically stable at high orders (e.g. 8th).

    Supports:
      - bandpass: `low_hz=lo, high_hz=hi`
      - lowpass:  `low_hz=None, high_hz=cutoff`
      - highpass: `low_hz=cutoff, high_hz=None`
    """
    if low_hz is None and high_hz is None:
        return np.asarray(x)

    nyq = 0.5 * float(fs)
    if low_hz is not None and high_hz is not None:
        if not (0.0 < low_hz < high_hz < nyq):
            raise ValueError(
                f"Bandpass cutoffs ({low_hz}, {high_hz}) must satisfy 0 < low < high < {nyq}."
            )
        wn: Union[float, List[float]] = [float(low_hz), float(high_hz)]
        btype = "bandpass"
    elif high_hz is not None:
        if not (0.0 < high_hz < nyq):
            raise ValueError(f"Lowpass cutoff {high_hz} must satisfy 0 < high < {nyq}.")
        wn = float(high_hz)
        btype = "lowpass"
    else:
        assert low_hz is not None
        if not (0.0 < low_hz < nyq):
            raise ValueError(f"Highpass cutoff {low_hz} must satisfy 0 < low < {nyq}.")
        wn = float(low_hz)
        btype = "highpass"

    arr = np.asarray(x)
    orig_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32
    sos = sp_signal.butter(int(order), wn, btype=btype, fs=float(fs), output="sos")
    filtered = sp_signal.sosfiltfilt(sos, arr.astype(np.float64, copy=False), axis=-1)
    return filtered.astype(orig_dtype, copy=False)


# =============================================================================
# Spectral Whitening (Welch RMS Magnitude + Hann Window + COLA ISTFT)
# =============================================================================
def spectral_whiten_trial(
    signal: Union[np.ndarray, torch.Tensor],
    baseline: Union[np.ndarray, torch.Tensor],
    n_fft: int,
    overlap: float = 0.75,
    eps_scale: float = 0.01,
    fs: Optional[float] = None,
    passband_hz: Optional[Tuple[float, float]] = None,
    whiten_baseline: bool = True,
) -> Union[
    np.ndarray,
    torch.Tensor,
    Tuple[np.ndarray, np.ndarray],
    Tuple[torch.Tensor, torch.Tensor],
]:
    """
    Frequency-domain baseline whitening using a shared per-trial transfer function:
        B_bar(c, f) = sqrt(mean_k(|STFT(baseline)|^2))       [Welch RMS, center=False]
        eps(c)      = eps_scale * mean_f(B_bar(c, f))        [global floor across all freqs]
        G(c, f)     = mask(f) / (B_bar(c, f) + eps(c))       [shared zero-phase filter]
        x_out       = ISTFT(STFT(signal)   * G)              [Hann + COLA]
        b_out       = ISTFT(STFT(baseline) * G)              [when whiten_baseline=True]

    Accepts shapes (C, T) or (N, C, T) for `signal` and (C, Tb) or (N, C, Tb) for `baseline`.
    Returns `(x_rec, b_rec)` if `whiten_baseline=True`, else `x_rec`.
    """
    is_numpy = isinstance(signal, np.ndarray)
    x = torch.as_tensor(signal, dtype=torch.float32)
    b = torch.as_tensor(baseline, dtype=torch.float32)

    squeeze_batch = False
    if x.ndim == 2:
        x = x.unsqueeze(0)
        b = b.unsqueeze(0)
        squeeze_batch = True
    elif x.ndim != 3:
        raise ValueError(f"Expected 2D or 3D signal tensor, got shape {tuple(x.shape)}")

    hop = int(round(n_fft * (1.0 - overlap)))
    if hop <= 0 or (n_fft % hop) != 0:
        raise ValueError(
            f"hop={hop} (from n_fft={n_fft}, overlap={overlap}) must divide n_fft for Hann COLA."
        )

    n_trials, n_ch, n_samples = x.shape
    n_base = b.shape[-1]
    win = torch.hann_window(n_fft, periodic=True, dtype=x.dtype, device=x.device)

    b_flat = b.reshape(n_trials * n_ch, n_base)
    x_flat = x.reshape(n_trials * n_ch, n_samples)

    # 1. Baseline Welch RMS amplitude (center=False avoids zero-pad edge distortion)
    b_stft_welch = torch.stft(
        b_flat,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=False,
        return_complex=True,
    )
    b_rms = torch.sqrt(torch.mean(b_stft_welch.abs().pow(2), dim=-1, keepdim=True))

    # 2. Shared transfer function: G(c, f) = mask(f) / (B_bar(c, f) + eps(c))
    eps = eps_scale * b_rms.mean(dim=-2, keepdim=True) + 1e-12
    inv_gain = 1.0 / (b_rms + eps)

    if passband_hz is not None and fs is not None:
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / fs).to(x.device)
        f_lo, f_hi = passband_hz
        mask = ((freqs >= f_lo) & (freqs <= f_hi)).to(x.dtype)
        inv_gain = inv_gain * mask[None, :, None]

    # 3. Apply shared filter to trial (center=True for exact COLA reconstruction)
    x_stft = torch.stft(
        x_flat,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        return_complex=True,
    )
    x_rec = torch.istft(
        x_stft * inv_gain,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        length=n_samples,
    ).reshape(n_trials, n_ch, n_samples)

    if not whiten_baseline:
        if squeeze_batch:
            x_rec = x_rec.squeeze(0)
        return x_rec.cpu().numpy() if is_numpy else x_rec

    # 4. Apply exact same filter to baseline so both live in the identical whitened domain
    b_stft_full = torch.stft(
        b_flat,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        return_complex=True,
    )
    b_rec = torch.istft(
        b_stft_full * inv_gain,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        length=n_base,
    ).reshape(n_trials, n_ch, n_base)

    if squeeze_batch:
        x_rec = x_rec.squeeze(0)
        b_rec = b_rec.squeeze(0)

    if is_numpy:
        return x_rec.cpu().numpy(), b_rec.cpu().numpy()
    return x_rec, b_rec


# =============================================================================
# Shannon Entropy & Channel Selection Metrics (Dataset-Agnostic)
# =============================================================================
def shannon_entropy(
    x: np.ndarray,
    bins: int = 64,
    eps: float = 1e-12,
    clip_percentile: Optional[float] = None,
    chunk_size: int = 8192,
) -> np.ndarray:
    """
    Fast, vectorized empirical Shannon entropy (bits, base 2) along the last axis.
    Matches `np.histogram(..., bins=bins)` to floating-point precision.
    """
    x = np.asarray(x)
    orig_shape = x.shape[:-1]
    t_len = x.shape[-1]
    x2d = np.ascontiguousarray(x.reshape(-1, t_len), dtype=np.float64)
    n_rows = x2d.shape[0]
    out = np.empty(n_rows, dtype=np.float64)

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        blk = x2d[start:end]
        b_len = end - start

        if clip_percentile is not None and clip_percentile > 0.0:
            lo = np.percentile(blk, clip_percentile, axis=-1, keepdims=True)
            hi = np.percentile(blk, 100.0 - clip_percentile, axis=-1, keepdims=True)
            blk = np.clip(blk, lo, hi)

        xmin = blk.min(axis=-1, keepdims=True)
        xmax = blk.max(axis=-1, keepdims=True)
        span = xmax - xmin

        idx = np.zeros((b_len, t_len), dtype=np.int32)
        valid = span[:, 0] > eps
        if np.any(valid):
            scaled = (blk[valid] - xmin[valid]) / span[valid] * bins
            idx[valid] = np.clip(scaled.astype(np.int32), 0, bins - 1)

        offsets = (np.arange(b_len, dtype=np.int64) * bins)[:, None]
        counts = np.bincount(
            (idx + offsets).ravel(), minlength=b_len * bins
        ).reshape(b_len, bins)

        probs = counts / float(t_len)
        nz = probs > 0.0
        ent = np.zeros_like(probs)
        ent[nz] = -probs[nz] * np.log2(probs[nz])
        out[start:end] = ent.sum(axis=-1)

    return out.reshape(orig_shape)


def compute_weighted_baseline_stats(
    trials: np.ndarray,
    baselines: np.ndarray,
    fs: float,
    window_sec: float = 1.0,
    bins: int = 16,
    temperature: float = 1.0,
    clip_percentile: Optional[float] = 1.0,
    eps: float = 1e-12,
    weight_method: str = "tanh",
    stride_sec: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-trial weighted baseline-subtracted entropy statistics:
      1. Slice baseline into `window_sec` windows at `stride_sec` intervals
         and average their entropies -> H_base_avg(n, c).
      2. Slice trial into `window_sec` windows at `stride_sec` intervals -> H_w(n, c).
      3. Deviation: delta_H_w = H_w - H_base_avg.
      4. Window weights use either tanh or softmax over |delta_H_w| / temperature.
      5. Total weight: W_{n,c} = sum_w(w_w).
         Trial score:  D_{n,c} = sum_w(w_w * delta_H_w) / (W_{n,c} + eps).
         Within-trial weighted variance:
                       V_{n,c} = sum_w(w_w * (delta_H_w - D_{n,c})^2) / (W_{n,c} + eps).

    Returns:
        trial_delta:  (N, C)
        trial_var:    (N, C)
        trial_weight: (N, C)
    """
    t_len = trials.shape[-1]
    b_len = baselines.shape[-1]
    win_len = int(round(window_sec * fs))
    if win_len < 1:
        raise ValueError(f"window_sec={window_sec}s with fs={fs}Hz gives win_len < 1.")
    if stride_sec is None:
        stride_sec = window_sec
    stride_len = int(round(stride_sec * fs))
    if stride_len < 1:
        raise ValueError(f"stride_sec={stride_sec}s with fs={fs}Hz gives stride_len < 1.")

    n_wins = 1 + (t_len - win_len) // stride_len
    n_base_wins = 1 + (b_len - win_len) // stride_len
    if n_wins < 1 or n_base_wins < 1:
        raise ValueError(
            f"window_sec={window_sec}s exceeds trial ({t_len / fs:.2f}s) "
            f"or baseline ({b_len / fs:.2f}s) length."
        )

    trial_windows = np.lib.stride_tricks.sliding_window_view(trials, win_len, axis=-1)[
        :, :, : n_wins * stride_len : stride_len, :
    ]
    base_windows = np.lib.stride_tricks.sliding_window_view(baselines, win_len, axis=-1)[
        :, :, : n_base_wins * stride_len : stride_len, :
    ]

    h_win = shannon_entropy(trial_windows, bins=bins, clip_percentile=clip_percentile)  # (N, C, W)
    h_base = shannon_entropy(
        base_windows, bins=bins, clip_percentile=clip_percentile
    ).mean(axis=-1)  # (N, C)

    delta_h = h_win - h_base[:, :, None]  # (N, C, W)

    scaled_delta = np.abs(delta_h) / max(temperature, 1e-6)
    method = weight_method.lower()
    if method == "tanh":
        weights = np.tanh(scaled_delta)
    elif method == "softmax":
        shifted = scaled_delta - np.max(scaled_delta, axis=-1, keepdims=True)
        exp_scores = np.exp(shifted)
        weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    else:
        raise ValueError(
            f"Unknown weight_method '{weight_method}'. Choose 'tanh' or 'softmax'."
        )
    trial_weight = np.sum(weights, axis=-1)  # (N, C)
    trial_delta = np.sum(weights * delta_h, axis=-1) / (trial_weight + eps)  # (N, C)
    trial_var = (
        np.sum(weights * (delta_h - trial_delta[:, :, None]) ** 2, axis=-1)
        / (trial_weight + eps)
    )  # (N, C)

    return trial_delta, trial_var, trial_weight


def compute_channel_selection_features(
    trials: np.ndarray,
    baselines: np.ndarray,
    fs: float,
    entropy_bins: int = 64,
    window_entropy_bins: int = 16,
    clip_percentile: Optional[float] = 1.0,
    end_window_sec: float = 1.0,
    end_temp: float = 1.0,
    eps: float = 1e-12,
    end_weight_method: str = "tanh",
    end_stride_sec: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute all label-agnostic per-trial entropy features for a batch of trials once:
      - full_entropy: (N, C) full-trial Shannon entropy (used by En, EnD, Fisher)
      - trial_delta:  (N, C) weighted mean delta-H (used by WEnD, WFisher)
      - trial_var:    (N, C) weighted within-trial variance (used by WFisher)
      - trial_weight: (N, C) total window weight
    """
    full_entropy = shannon_entropy(
        trials, bins=entropy_bins, clip_percentile=clip_percentile
    )
    trial_delta, trial_var, trial_weight = compute_weighted_baseline_stats(
        trials=trials,
        baselines=baselines,
        fs=fs,
        window_sec=end_window_sec,
        bins=window_entropy_bins,
        temperature=end_temp,
        weight_method=end_weight_method,
        clip_percentile=clip_percentile,
        eps=eps,
        stride_sec=end_stride_sec,
    )
    return {
        "full_entropy": full_entropy,
        "trial_delta": trial_delta,
        "trial_var": trial_var,
        "trial_weight": trial_weight,
    }


# =============================================================================
# Fast Scoring Helpers Operating Directly on Precomputed (N, C) Feature Arrays
# =============================================================================
def compute_en_scores_from_entropy(ent: np.ndarray) -> np.ndarray:
    """Unsupervised En score per channel from precomputed trial entropies (N, C)."""
    return np.asarray(ent, dtype=np.float64).mean(axis=0)


def compute_end_scores_from_entropy(ent: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Classical EnD score per channel from precomputed trial entropies (N, C)."""
    ent = np.asarray(ent, dtype=np.float64)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("EnD requires at least 2 distinct classes in labels.")

    class_means = [ent[labels == c].mean(axis=0) for c in classes]
    if len(classes) == 2:
        return np.abs(class_means[1] - class_means[0])

    diffs = [
        np.abs(class_means[i] - class_means[j])
        for i in range(len(classes))
        for j in range(i + 1, len(classes))
    ]
    return np.mean(diffs, axis=0)


def compute_fisher_scores_from_features(
    feats: np.ndarray,
    labels: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Standard (unweighted) Fisher Discriminant Ratio from precomputed (N, C) features."""
    feats = np.asarray(feats, dtype=np.float64)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("Fisher score requires at least 2 distinct classes.")

    if len(classes) == 2:
        f0 = feats[labels == classes[0]]
        f1 = feats[labels == classes[1]]
        num = (f1.mean(axis=0) - f0.mean(axis=0)) ** 2
        den = f1.var(axis=0) + f0.var(axis=0) + eps
        return num / den

    grand_mean = feats.mean(axis=0)
    between = np.zeros(feats.shape[1], dtype=np.float64)
    within = np.zeros(feats.shape[1], dtype=np.float64)
    for c in classes:
        fc = feats[labels == c]
        n_c = len(fc)
        between += n_c * (fc.mean(axis=0) - grand_mean) ** 2
        within += n_c * fc.var(axis=0)
    return between / (within + eps)


def compute_weighted_end_scores_from_stats(
    trial_delta: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """Weighted baseline-subtracted EnD (WEnD) from precomputed trial deltas."""
    trial_delta = np.asarray(trial_delta, dtype=np.float64)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("Weighted EnD requires at least 2 distinct classes.")

    class_means = [trial_delta[labels == c].mean(axis=0) for c in classes]

    if len(classes) == 2:
        return np.abs(class_means[1] - class_means[0])

    diffs = [
        np.abs(class_means[i] - class_means[j])
        for i in range(len(classes))
        for j in range(i + 1, len(classes))
    ]
    return np.mean(diffs, axis=0)


def compute_weighted_fisher_scores_from_stats(
    trial_delta: np.ndarray,
    trial_var: np.ndarray,
    trial_weight: np.ndarray,
    labels: np.ndarray,
    use_within_trial_var: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Weighted baseline-subtracted Fisher (WFisher) from per-trial (D, V) stats.

    `trial_weight` is accepted for compatibility with the shared feature tuple but
    intentionally does not weight trials across classes.
    """
    trial_delta = np.asarray(trial_delta, dtype=np.float64)
    trial_var = np.asarray(trial_var, dtype=np.float64)
    _ = trial_weight
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("Weighted Fisher requires at least 2 distinct classes.")

    class_stats = []
    for c in classes:
        mask = labels == c
        d_k = trial_delta[mask]
        v_k = trial_var[mask]
        n_k = int(np.sum(mask))
        mu_k = d_k.mean(axis=0)
        var_between = d_k.var(axis=0)
        var_within = v_k.mean(axis=0) if use_within_trial_var else 0.0
        class_stats.append((n_k, mu_k, var_between + var_within))

    if len(classes) == 2:
        _, mu0, var0 = class_stats[0]
        _, mu1, var1 = class_stats[1]
        return (mu1 - mu0) ** 2 / (var1 + var0 + eps)

    total_n = sum(st[0] for st in class_stats)
    grand_mu = sum(st[0] * st[1] for st in class_stats) / total_n
    between = sum(st[0] * (st[1] - grand_mu) ** 2 for st in class_stats)
    within = sum(st[0] * st[2] for st in class_stats)
    return between / (within + eps)


# =============================================================================
# Standalone Waveform-Level Scorers (Backward-Compatible Wrappers)
# =============================================================================
def compute_en_scores(
    trials: np.ndarray,
    bins: int = 64,
    clip_percentile: Optional[float] = None,
) -> np.ndarray:
    """Unsupervised Shannon Entropy (En) score per channel from raw waveforms (N, C, T)."""
    ent = shannon_entropy(trials, bins=bins, clip_percentile=clip_percentile)
    return compute_en_scores_from_entropy(ent)


def compute_end_scores(
    trials: np.ndarray,
    labels: np.ndarray,
    bins: int = 64,
    clip_percentile: Optional[float] = None,
) -> np.ndarray:
    """Classical Entropy Difference (EnD) per channel from raw waveforms (N, C, T)."""
    ent = shannon_entropy(trials, bins=bins, clip_percentile=clip_percentile)
    return compute_end_scores_from_entropy(ent, labels)


def compute_weighted_baseline_end_scores(
    trials: np.ndarray,
    baselines: np.ndarray,
    labels: np.ndarray,
    fs: float,
    window_sec: float = 1.0,
    bins: int = 16,
    temperature: float = 1.0,
    clip_percentile: Optional[float] = 1.0,
    eps: float = 1e-12,
    weight_method: str = "tanh",
    stride_sec: Optional[float] = None,
) -> np.ndarray:
    """Weighted baseline-subtracted EnD (WEnD) from waveforms."""
    trial_delta, _, _ = compute_weighted_baseline_stats(
        trials=trials,
        baselines=baselines,
        fs=fs,
        window_sec=window_sec,
        bins=bins,
        temperature=temperature,
        weight_method=weight_method,
        clip_percentile=clip_percentile,
        eps=eps,
        stride_sec=stride_sec,
    )
    return compute_weighted_end_scores_from_stats(trial_delta, labels)


def compute_weighted_baseline_fisher_scores(
    trials: np.ndarray,
    baselines: np.ndarray,
    labels: np.ndarray,
    fs: float,
    window_sec: float = 1.0,
    bins: int = 16,
    temperature: float = 1.0,
    clip_percentile: Optional[float] = 1.0,
    use_within_trial_var: bool = True,
    eps: float = 1e-12,
    weight_method: str = "tanh",
    stride_sec: Optional[float] = None,
) -> np.ndarray:
    """Weighted baseline-subtracted Fisher ratio (WFisher) from waveforms."""
    trial_delta, trial_var, trial_weight = compute_weighted_baseline_stats(
        trials=trials,
        baselines=baselines,
        fs=fs,
        window_sec=window_sec,
        bins=bins,
        temperature=temperature,
        weight_method=weight_method,
        clip_percentile=clip_percentile,
        eps=eps,
        stride_sec=stride_sec,
    )
    return compute_weighted_fisher_scores_from_stats(
        trial_delta,
        trial_var,
        trial_weight,
        labels,
        use_within_trial_var=use_within_trial_var,
        eps=eps,
    )


def compute_fisher_scores(
    trials: np.ndarray,
    labels: np.ndarray,
    feature_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    bins: int = 64,
    clip_percentile: Optional[float] = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Standard (unweighted) Fisher Discriminant Ratio per channel from waveforms."""
    if feature_fn is None:
        feats = shannon_entropy(trials, bins=bins, clip_percentile=clip_percentile)
    else:
        feats = np.asarray(feature_fn(trials), dtype=np.float64)
    return compute_fisher_scores_from_features(feats, labels, eps=eps)


# =============================================================================
# Ranking & Unified Channel-Selection Orchestrators (Shared-Compute)
# =============================================================================
def rank_channels(
    scores: np.ndarray,
    channel_names: Optional[Sequence[str]] = None,
    top_k: Optional[int] = None,
) -> Dict:
    """Sort channels descending by score and package into a JSON-ready dict."""
    scores = np.asarray(scores, dtype=np.float64)
    n_ch = len(scores)
    names = list(channel_names) if channel_names is not None else [f"Ch{i}" for i in range(n_ch)]
    order = np.argsort(scores)[::-1].tolist()
    k = n_ch if top_k is None else min(int(top_k), n_ch)
    top_idx = order[:k]

    return {
        "top_k": k,
        "top_indices": top_idx,
        "top_names": [names[i] for i in top_idx],
        "top_scores": [round(float(scores[i]), 6) for i in top_idx],
        "full_ranking_indices": order,
        "full_ranking_names": [names[i] for i in order],
        "all_scores": {names[i]: round(float(scores[i]), 6) for i in range(n_ch)},
    }


def run_channel_selection_from_precomputed(
    labels: np.ndarray,
    selectors: Iterable[str] = ("en", "end", "end_weighted", "fisher", "fisher_weighted"),
    full_entropy: Optional[np.ndarray] = None,
    weighted_stats: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    channel_names: Optional[Sequence[str]] = None,
    top_k: Optional[int] = None,
    use_within_trial_var: bool = True,
) -> Dict[str, Dict]:
    """
    Score and rank channels directly from precomputed per-trial arrays:
      - `full_entropy`: (N, C)
      - `weighted_stats`: tuple `(trial_delta, trial_var, trial_weight)` each (N, C)
    Runs in microseconds per split/target/label_mode.
    """
    results: Dict[str, Dict] = {}
    for method in selectors:
        m = method.lower()
        if m == "en":
            if full_entropy is None:
                raise ValueError("`en` requires `full_entropy`.")
            scores = compute_en_scores_from_entropy(full_entropy)
        elif m == "end":
            if full_entropy is None:
                raise ValueError("`end` requires `full_entropy`.")
            scores = compute_end_scores_from_entropy(full_entropy, labels)
        elif m == "fisher":
            if full_entropy is None:
                raise ValueError("`fisher` requires `full_entropy`.")
            scores = compute_fisher_scores_from_features(full_entropy, labels)
        elif m == "end_weighted":
            if weighted_stats is None:
                raise ValueError("`end_weighted` requires `weighted_stats`.")
            trial_delta, _, _ = weighted_stats
            scores = compute_weighted_end_scores_from_stats(trial_delta, labels)
        elif m == "fisher_weighted":
            if weighted_stats is None:
                raise ValueError("`fisher_weighted` requires `weighted_stats`.")
            trial_delta, trial_var, trial_weight = weighted_stats
            scores = compute_weighted_fisher_scores_from_stats(
                trial_delta,
                trial_var,
                trial_weight,
                labels,
                use_within_trial_var=use_within_trial_var,
            )
        else:
            raise ValueError(f"Unknown channel selector: {method}")

        results[m] = rank_channels(scores, channel_names=channel_names, top_k=top_k)
    return results


def run_channel_selection(
    trials: np.ndarray,
    labels: np.ndarray,
    selectors: Iterable[str] = ("en", "end", "end_weighted", "fisher", "fisher_weighted"),
    baselines: Optional[np.ndarray] = None,
    fs: Optional[float] = None,
    channel_names: Optional[Sequence[str]] = None,
    top_k: Optional[int] = None,
    entropy_bins: int = 64,
    window_entropy_bins: int = 16,
    clip_percentile: Optional[float] = 1.0,
    end_window_sec: float = 1.0,
    end_temp: float = 1.0,
    use_within_trial_var: bool = True,
    end_weight_method: str = "tanh",
    end_stride_sec: Optional[float] = None,
) -> Dict[str, Dict]:
    """
    Run all requested dataset-agnostic channel selectors on training waveforms,
    computing full-trial entropy once (for en/end/fisher) and window-weighted stats
    once (for end_weighted/fisher_weighted).
    """
    selector_list = [m.lower() for m in selectors]
    needs_full = any(m in ("en", "end", "fisher") for m in selector_list)
    needs_weighted = any(m in ("end_weighted", "fisher_weighted") for m in selector_list)

    full_entropy = (
        shannon_entropy(trials, bins=entropy_bins, clip_percentile=clip_percentile)
        if needs_full
        else None
    )

    weighted_stats = None
    if needs_weighted:
        if baselines is None or fs is None:
            raise ValueError("Weighted selectors require `baselines` and `fs`.")
        weighted_stats = compute_weighted_baseline_stats(
            trials=trials,
            baselines=baselines,
            fs=fs,
            window_sec=end_window_sec,
            bins=window_entropy_bins,
            temperature=end_temp,
            weight_method=end_weight_method,
            clip_percentile=clip_percentile,
            stride_sec=end_stride_sec,
        )

    return run_channel_selection_from_precomputed(
        labels=labels,
        selectors=selector_list,
        full_entropy=full_entropy,
        weighted_stats=weighted_stats,
        channel_names=channel_names,
        top_k=top_k,
        use_within_trial_var=use_within_trial_var,
    )