"""
Dataset-agnostic signal processing, label normalization, and channel selection utilities.
"""

from __future__ import annotations

import random
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch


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


def compute_en_scores(
    trials: np.ndarray,
    bins: int = 64,
    clip_percentile: Optional[float] = None,
) -> np.ndarray:
    """
    Unsupervised Shannon Entropy (En) score per channel: mean entropy across trials.
    trials: (N, C, T) -> returns (C,).
    """
    ent = shannon_entropy(trials, bins=bins, clip_percentile=clip_percentile)  # (N, C)
    return ent.mean(axis=0)


def compute_end_scores(
    trials: np.ndarray,
    labels: np.ndarray,
    bins: int = 64,
    clip_percentile: Optional[float] = None,
) -> np.ndarray:
    """
    Classical Entropy Difference (EnD) per channel:
      - Binary: |mean(H | y=1) - mean(H | y=0)|
      - Multi-class: mean pairwise absolute difference of class-mean entropies.
    trials: (N, C, T), labels: (N,) -> returns (C,).
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("EnD requires at least 2 distinct classes in labels.")

    ent = shannon_entropy(trials, bins=bins, clip_percentile=clip_percentile)  # (N, C)
    class_means = [ent[labels == c].mean(axis=0) for c in classes]

    if len(classes) == 2:
        return np.abs(class_means[1] - class_means[0])

    diffs = [
        np.abs(class_means[i] - class_means[j])
        for i in range(len(classes))
        for j in range(i + 1, len(classes))
    ]
    return np.mean(diffs, axis=0)

def compute_weighted_baseline_delta_h(
    trials: np.ndarray,
    baselines: np.ndarray,
    fs: float,
    window_sec: float = 2.0,
    bins: int = 32,
    temperature: float = 1.0,
    clip_z: float = 3.0,
    clip_percentile: Optional[float] = None,
) -> np.ndarray:
    """Return per-trial deviation-weighted baseline-subtracted entropy (N, C)."""
    n_trials, n_ch, t_len = trials.shape
    win_len = int(round(window_sec * fs))
    n_wins = t_len // win_len
    if n_wins < 1:
        raise ValueError(f"window_sec={window_sec}s exceeds trial length {t_len / fs:.2f}s.")

    trimmed = trials[:, :, : n_wins * win_len].reshape(n_trials, n_ch, n_wins, win_len)
    h_win = shannon_entropy(trimmed, bins=bins, clip_percentile=clip_percentile)
    h_base = shannon_entropy(baselines, bins=bins, clip_percentile=clip_percentile)
    delta_h = h_win - h_base[:, :, None]

    mag = np.clip(np.abs(delta_h), 0.0, clip_z) / max(temperature, 1e-6)
    mag = mag - mag.max(axis=-1, keepdims=True)
    weights = np.exp(mag)
    weights /= weights.sum(axis=-1, keepdims=True) + 1e-12
    return np.sum(weights * delta_h, axis=-1)  # (N, C)


def compute_weighted_baseline_end_scores(
    trials: np.ndarray,
    baselines: np.ndarray,
    labels: np.ndarray,
    fs: float,
    window_sec: float = 2.0,
    bins: int = 32,
    temperature: float = 1.0,
    clip_z: float = 3.0,
    clip_percentile: Optional[float] = None,
) -> np.ndarray:
    """
    Deviation-Weighted Baseline-Subtracted EnD:
      1. Compute baseline entropy H_base(n, c).
      2. Slice trial into non-overlapping `window_sec` windows -> H_t(n, c).
      3. Deviation delta_H_t = H_t - H_base.
      4. Softmax weights across time on clipped |delta_H_t| / temperature.
      5. Trial score = sum_t(w_t * delta_H_t); EnD = class mean difference.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("Weighted EnD requires at least 2 distinct classes.")

    n_trials, n_ch, t_len = trials.shape
    win_len = int(round(window_sec * fs))
    n_wins = t_len // win_len
    if n_wins < 1:
        raise ValueError(f"window_sec={window_sec}s exceeds trial length {t_len / fs:.2f}s.")

    # Truncate remainder and reshape into (N, C, n_wins, win_len)
    trimmed = trials[:, :, : n_wins * win_len].reshape(n_trials, n_ch, n_wins, win_len)
    h_win = shannon_entropy(trimmed, bins=bins, clip_percentile=clip_percentile)     # (N, C, W)
    h_base = shannon_entropy(baselines, bins=bins, clip_percentile=clip_percentile)  # (N, C)

    delta_h = h_win - h_base[:, :, None]  # (N, C, W)

    # Clipped softmax attention over time to focus on emotional peaks without artifact blow-up
    mag = np.clip(np.abs(delta_h), 0.0, clip_z) / max(temperature, 1e-6)
    mag = mag - mag.max(axis=-1, keepdims=True)
    weights = np.exp(mag)
    weights /= weights.sum(axis=-1, keepdims=True) + 1e-12

    trial_delta = np.sum(weights * delta_h, axis=-1)  # (N, C)
    class_means = [trial_delta[labels == c].mean(axis=0) for c in classes]

    if len(classes) == 2:
        return np.abs(class_means[1] - class_means[0])

    diffs = [
        np.abs(class_means[i] - class_means[j])
        for i in range(len(classes))
        for j in range(i + 1, len(classes))
    ]
    return np.mean(diffs, axis=0)


def compute_fisher_scores(
    trials: np.ndarray,
    labels: np.ndarray,
    feature_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    bins: int = 64,
    clip_percentile: Optional[float] = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Fisher Discriminant Ratio per channel:
      - Binary: (mu_1 - mu_0)^2 / (var_1 + var_0 + eps)
      - Multi-class: between-class variance / within-class variance.
    Defaults to Shannon entropy as the channel scalar feature (variance-normalized EnD),
    or accepts any custom `feature_fn(trials) -> (N, C)`.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("Fisher score requires at least 2 distinct classes.")

    if feature_fn is None:
        feats = shannon_entropy(trials, bins=bins, clip_percentile=clip_percentile)
    else:
        feats = np.asarray(feature_fn(trials), dtype=np.float64)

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


# =============================================================================
# Ranking & Unified Channel-Selection Orchestrator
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


def run_channel_selection(
    trials: np.ndarray,
    labels: np.ndarray,
    selectors: Iterable[str] = ("en", "end", "end_weighted", "fisher"),
    baselines: Optional[np.ndarray] = None,
    fs: Optional[float] = None,
    channel_names: Optional[Sequence[str]] = None,
    top_k: Optional[int] = None,
    entropy_bins: int = 64,
    window_entropy_bins: int = 32,
    clip_percentile: Optional[float] = None,
    end_window_sec: float = 2.0,
    end_temp: float = 1.0,
    end_clip_z: float = 3.0,
) -> Dict[str, Dict]:
    """
    Run all requested dataset-agnostic channel selectors on training data.
    """
    results: Dict[str, Dict] = {}
    for method in selectors:
        m = method.lower()
        if m == "en":
            scores = compute_en_scores(
                trials, bins=entropy_bins, clip_percentile=clip_percentile
            )
        elif m == "end":
            scores = compute_end_scores(
                trials, labels, bins=entropy_bins, clip_percentile=clip_percentile
            )
        elif m == "end_weighted":
            if baselines is None or fs is None:
                raise ValueError("`end_weighted` requires `baselines` and `fs`.")
            scores = compute_weighted_baseline_end_scores(
                trials=trials,
                baselines=baselines,
                labels=labels,
                fs=fs,
                window_sec=end_window_sec,
                bins=window_entropy_bins,
                temperature=end_temp,
                clip_z=end_clip_z,
                clip_percentile=clip_percentile,
            )
        elif m == "fisher":
            scores = compute_fisher_scores(
                trials, labels, bins=entropy_bins, clip_percentile=clip_percentile
            )
            
        elif m == "fisher_weighted":
            if baselines is None or fs is None:
                raise ValueError("`fisher_weighted` requires `baselines` and `fs`.")
            scores = compute_fisher_scores(
                trials,
                labels,
                feature_fn=lambda tr: compute_weighted_baseline_delta_h(
                    trials=tr,
                    baselines=baselines,
                    fs=fs,
                    window_sec=end_window_sec,
                    bins=window_entropy_bins,
                    temperature=end_temp,
                    clip_z=end_clip_z,
                    clip_percentile=clip_percentile,
                ),
            )
            
        else:
            raise ValueError(f"Unknown channel selector: {method}")

        results[m] = rank_channels(scores, channel_names=channel_names, top_k=top_k)
    return results