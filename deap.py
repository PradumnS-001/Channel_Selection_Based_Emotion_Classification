"""
DEAP dataset pipeline:
  1. Download `manh123df/deap-dataset` locally (with retry) if not present.
  2. Cache Welch Hann COLA spectrally whitened subjects on disk.
  3. Perform seeded (or random if SEED=None) subject-wise (x, y, z) split.
  4. Provide blockable label normalization/binarization helpers for plotting.
  5. Run channel selection (raw vs. frequency-whitened) strictly on train subjects
     and save ranked electrodes to JSON and TXT.
"""

from __future__ import annotations

import json
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import configs as cfg
import functions as fn

# =============================================================================
# DEAP-Specific Constants (kept strictly out of configs.py)
# =============================================================================
KAGGLE_DATASET = "manh123df/deap-dataset"
FS = 128
N_SUBJECTS = 32
N_EEG_CHANNELS = 32
BASELINE_SEC = 3
TRIAL_SEC = 60
BASELINE_SAMPLES = BASELINE_SEC * FS     # 384
TRIAL_SAMPLES = TRIAL_SEC * FS           # 7680
PASSBAND_HZ = (4.0, 44.0)                # official DEAP bandpass is 4-45 Hz

LABEL_COLS = {
    "valence": 0,
    "arousal": 1,
    "dominance": 2,
    "liking": 3,
}

# Standard DEAP 32-channel order (data_preprocessed_python)
DEAP_CHANNELS: List[str] = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]


# =============================================================================
# 1. Local Discovery & Retry-Safe Download
# =============================================================================
def _find_dat_dir(root: Path) -> Optional[Path]:
    """Locate directory containing s01.dat .. s32.dat under `root`."""
    if not root.exists():
        return None
    candidates = [root, root / "data_preprocessed_python", root / "deap-dataset" / "data_preprocessed_python"]
    for cand in candidates:
        if cand.is_dir() and all((cand / f"s{i:02d}.dat").is_file() for i in range(1, N_SUBJECTS + 1)):
            return cand
    # Fallback recursive search (handles nested kagglehub layouts)
    for p in root.rglob("s01.dat"):
        parent = p.parent
        if all((parent / f"s{i:02d}.dat").is_file() for i in range(1, N_SUBJECTS + 1)):
            return parent
    return None


def ensure_deap_raw(
    data_root: str = cfg.DATA_ROOT,
    max_retries: int = cfg.DOWNLOAD_MAX_RETRIES,
    retry_delay: float = cfg.DOWNLOAD_RETRY_DELAY,
) -> Path:
    """
    Return path to folder containing s01.dat..s32.dat.
    Checks local `data_root/deap` first; downloads via kagglehub with retries if missing.
    """
    local_root = Path(data_root) / "DEAP"
    found = _find_dat_dir(local_root)
    if found is not None:
        return found

    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "DEAP files not found locally and `kagglehub` is not installed. "
            "Install with `pip install kagglehub` or place s01.dat..s32.dat under "
            f"`{local_root / 'data_preprocessed_python'}`."
        ) from exc

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[DEAP] Downloading `{KAGGLE_DATASET}` (attempt {attempt}/{max_retries})...")
            dl_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
            found = _find_dat_dir(dl_path)
            if found is None:
                raise FileNotFoundError(
                    f"Downloaded `{KAGGLE_DATASET}` to `{dl_path}`, but s01.dat..s32.dat were not found."
                )
            return found
        except Exception as err:
            last_err = err
            if attempt < max_retries:
                wait = retry_delay * attempt
                print(f"[DEAP] Download failed ({err}). Retrying in {wait:.1f}s...")
                time.sleep(wait)

    raise RuntimeError(
        f"Failed to download `{KAGGLE_DATASET}` after {max_retries} attempts."
    ) from last_err


# =============================================================================
# 2. Raw Loading & Cached Spectral Whitening
# =============================================================================
def _whiten_cache_tag() -> str:
    n_fft = int(round(cfg.WHITEN_WIN_SEC * FS))
    ov = int(round(cfg.WHITEN_OVERLAP * 100))
    mask_flag = int(cfg.WHITEN_MASK_STOPBAND)
    return f"nfft{n_fft}_ov{ov}_eps{cfg.WHITEN_EPS_SCALE}_mask{mask_flag}"


def load_subject_raw(dat_path: Path, target: str = cfg.TARGET) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load one DEAP subject (.dat pickle).
    Returns:
        trials:    (40, 32, 7680) float32
        baselines: (40, 32, 384)  float32
        labels:    (40,)          float64  (selected target column)
    """
    if target not in LABEL_COLS:
        raise ValueError(f"Unknown DEAP target '{target}'. Choose from {list(LABEL_COLS)}.")

    with open(dat_path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    eeg = np.asarray(raw["data"][:, :N_EEG_CHANNELS, :], dtype=np.float32)
    baselines = eeg[:, :, :BASELINE_SAMPLES]
    trials = eeg[:, :, BASELINE_SAMPLES : BASELINE_SAMPLES + TRIAL_SAMPLES]
    labels = np.asarray(raw["labels"][:, LABEL_COLS[target]], dtype=np.float64)
    return trials, baselines, labels


def load_or_whiten_subject(
    subject_id: int,
    raw_dir: Path,
    cache_dir: Path,
    whitened: bool = False,
    target: str = cfg.TARGET,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load a single subject's EEG either raw or frequency-whitened.
    When whitened=True, BOTH trials and baselines are filtered with the same
    Welch whitening transfer function and cached together in an .npz file.
    """
    dat_path = raw_dir / f"s{subject_id:02d}.dat"
    trials, baselines, labels = load_subject_raw(dat_path, target=target)
    if not whitened:
        return trials, baselines, labels

    tag = _whiten_cache_tag()
    sub_cache_dir = cache_dir / tag
    sub_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = sub_cache_dir / f"s{subject_id:02d}.npz"

    if cache_file.is_file():
        with np.load(cache_file) as data:
            return data["trials"], data["baselines"], labels

    n_fft = int(round(cfg.WHITEN_WIN_SEC * FS))
    passband = PASSBAND_HZ if cfg.WHITEN_MASK_STOPBAND else None
    trials_white, baselines_white = fn.spectral_whiten_trial(
        signal=trials,
        baseline=baselines,
        n_fft=n_fft,
        overlap=cfg.WHITEN_OVERLAP,
        eps_scale=cfg.WHITEN_EPS_SCALE,
        fs=FS,
        passband_hz=passband,
        whiten_baseline=True,
    )
    trials_white = trials_white.astype(np.float32)
    baselines_white = baselines_white.astype(np.float32)

    np.savez(cache_file, trials=trials_white, baselines=baselines_white)
    return trials_white, baselines_white, labels


def load_subjects_bundle(
    subject_ids: Sequence[int],
    raw_dir: Path,
    cache_dir: Path,
    whitened: bool = False,
    target: str = cfg.TARGET,
) -> Dict[str, np.ndarray]:
    """
    Blockable loader: returns pooled arrays for a given list of subjects.
    """
    all_trials, all_bases, all_labels, all_sids = [], [], [], []
    for sid in subject_ids:
        tr, ba, lb = load_or_whiten_subject(
            sid, raw_dir=raw_dir, cache_dir=cache_dir, whitened=whitened, target=target
        )
        all_trials.append(tr)
        all_bases.append(ba)
        all_labels.append(lb)
        all_sids.append(np.full(len(lb), sid, dtype=np.int32))

    return {
        "trials": np.concatenate(all_trials, axis=0),
        "baselines": np.concatenate(all_bases, axis=0),
        "raw_labels": np.concatenate(all_labels, axis=0),
        "subject_ids": np.concatenate(all_sids, axis=0),
    }


# =============================================================================
# 3. Blockable Label Pipeline (Easy to Import & Plot Pooled Labels)
# =============================================================================
def prepare_labels_block(
    raw_labels: np.ndarray,
    subject_ids: np.ndarray,
    label_mode: str = cfg.LABEL_MODE,
    dead_zone: Optional[Tuple[float, float]] = cfg.DEAD_ZONE,
    fixed_threshold: float = cfg.FIXED_THRESHOLD,
) -> Dict[str, np.ndarray]:
    """
    Modular label processing block so you can inspect/plot pooled labels
    before and after per-subject normalization or dead-zone filtering.
    """
    z_labels = fn.normalize_labels_per_subject(raw_labels, subject_ids)

    if label_mode == "zscore":
        binary, valid_mask = fn.binarize_labels(
            z_labels, threshold=0.0, dead_zone=dead_zone
        )
    elif label_mode == "fixed_threshold":
        binary, valid_mask = fn.binarize_labels(
            raw_labels, threshold=fixed_threshold, dead_zone=None
        )
    else:
        raise ValueError(f"Unknown LABEL_MODE '{label_mode}'. Use 'zscore' or 'fixed_threshold'.")

    return {
        "raw": raw_labels,
        "zscore": z_labels,
        "binary": binary,
        "valid_mask": valid_mask,
    }


# =============================================================================
# 4. Saving Electrode Results (JSON + Readable TXT)
# =============================================================================
def save_electrode_results(
    payload: Dict,
    output_root: str = cfg.OUTPUT_ROOT,
    target: str = cfg.TARGET,
    seed: Optional[int] = cfg.SEED,
) -> Tuple[Path, Path]:
    """Save channel selection rankings & split metadata to JSON and TXT."""
    out_dir = Path(output_root) / "deap"
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_tag = f"seed{seed}" if seed is not None else f"rand_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    stem = f"deap_channels_{target}_{cfg.LABEL_MODE}_b{cfg.ENTROPY_BINS}_{seed_tag}"
    json_path = out_dir / f"{stem}.json"
    txt_path = out_dir / f"{stem}.txt"

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(payload, jf, indent=2)

    lines = [
        f"DEAP Channel Selection Summary | Target: {target} | Seed: {seed}",
        f"Label Mode: {payload['meta']['label_mode']} | Dead Zone: {payload['meta']['dead_zone']}",
        f"Train Subjects ({len(payload['splits']['train'])}): {payload['splits']['train']}",
        f"Val Subjects   ({len(payload['splits']['val'])}): {payload['splits']['val']}",
        f"Test Subjects  ({len(payload['splits']['test'])}): {payload['splits']['test']}",
        f"Valid Train Trials: {payload['meta']['n_valid_train_trials']} / {payload['meta']['n_total_train_trials']}",
        "=" * 78,
    ]
    for mode_name in ("raw", "whitened"):
        lines.append(f"\n[{mode_name.upper()} INPUT]")
        for sel_name, info in payload["channel_selection"][mode_name].items():
            top_str = ", ".join(
                f"{ch}({sc:.4f})" for ch, sc in zip(info["top_names"], info["top_scores"])
            )
            lines.append(f"  {sel_name:<14s} Top-{info['top_k']}: {top_str}")

    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, txt_path


# =============================================================================
# 5. End-to-End Entry Point
# =============================================================================
def run_deap_channel_selection() -> Dict:
    raw_dir = ensure_deap_raw()
    cache_dir = Path(cfg.DATA_ROOT) / "deap" / "whitened_cache"
    print(f"[DEAP] Using raw data from: {raw_dir}")

    # Subject-wise (train, val, test) split
    all_subjects = list(range(1, N_SUBJECTS + 1))
    splits = fn.split_groups(all_subjects, split=cfg.SPLIT, seed=cfg.SEED)
    train_sids = splits["train"]
    print(
        f"[DEAP] Subject split (seed={cfg.SEED}): "
        f"train={len(train_sids)}, val={len(splits['val'])}, test={len(splits['test'])}"
    )

    # Pre-cache whitened files for ALL 32 subjects if missing so downstream training is instant
    print(f"[DEAP] Checking/building whitened cache (`{_whiten_cache_tag()}`)...")
    for sid in all_subjects:
        load_or_whiten_subject(sid, raw_dir, cache_dir, whitened=True, target=cfg.TARGET)

    # Load training subjects in both modes (without & with frequency baseline removal)
    train_raw = load_subjects_bundle(train_sids, raw_dir, cache_dir, whitened=False, target=cfg.TARGET)
    train_white = load_subjects_bundle(train_sids, raw_dir, cache_dir, whitened=True, target=cfg.TARGET)

    # Blockable label preparation (fitted strictly on training subjects)
    label_info = prepare_labels_block(
    train_raw["raw_labels"],
    train_raw["subject_ids"],
    label_mode=cfg.LABEL_MODE,
    dead_zone=cfg.DEAD_ZONE,
    fixed_threshold=cfg.FIXED_THRESHOLD,
)
    valid = label_info["valid_mask"]
    y_train = label_info["binary"][valid]

    print(
        f"[DEAP] Target='{cfg.TARGET}' | Valid train trials: {int(valid.sum())}/{len(valid)} "
        f"(High={int((y_train == 1).sum())}, Low={int((y_train == 0).sum())})"
    )

    # Run all channel selectors on RAW and WHITENED training data
    sel_kwargs = dict(
        selectors=cfg.CHANNEL_SELECTORS,
        fs=FS,
        channel_names=DEAP_CHANNELS,
        top_k=cfg.TOP_K_CHANNELS,
        entropy_bins=cfg.ENTROPY_BINS,
        window_entropy_bins=cfg.WINDOW_ENTROPY_BINS,
        clip_percentile=cfg.ENTROPY_CLIP_PERCENTILE,
        end_window_sec=cfg.END_WINDOW_SEC,
        end_temp=cfg.END_SOFTMAX_TEMP,
        end_clip_z=cfg.END_CLIP_Z,
    )

    print("[DEAP] Running channel selection on RAW signals...")
    raw_selection = fn.run_channel_selection(
        trials=train_raw["trials"][valid],
        baselines=train_raw["baselines"][valid],
        labels=y_train,
        **sel_kwargs,
    )

    print("[DEAP] Running channel selection on WHITENED signals...")
    white_selection = fn.run_channel_selection(
        trials=train_white["trials"][valid],
        baselines=train_white["baselines"][valid],
        labels=y_train,
        **sel_kwargs,
    )

    payload = {
        "meta": {
            "dataset": "deap",
            "kaggle_source": KAGGLE_DATASET,
            "target": cfg.TARGET,
            "seed": cfg.SEED,
            "split_config": list(cfg.SPLIT),
            "label_mode": cfg.LABEL_MODE,
            "dead_zone": list(cfg.DEAD_ZONE) if cfg.DEAD_ZONE is not None else None,
            "fixed_threshold": cfg.FIXED_THRESHOLD,
            "whiten_cache_tag": _whiten_cache_tag(),
            "entropy_bins": cfg.ENTROPY_BINS,
            "window_entropy_bins": cfg.WINDOW_ENTROPY_BINS,
            "n_total_train_trials": int(len(valid)),
            "n_valid_train_trials": int(valid.sum()),
            "n_high_train": int((y_train == 1).sum()),
            "n_low_train": int((y_train == 0).sum()),
        },
        "splits": splits,
        "channel_selection": {
            "raw": raw_selection,
            "whitened": white_selection,
        },
    }

    json_path, txt_path = save_electrode_results(
    payload, output_root=cfg.OUTPUT_ROOT, target=cfg.TARGET, seed=cfg.SEED
)
    print(f"[DEAP] Saved results to:\n  - {json_path}\n  - {txt_path}")
    return payload


if __name__ == "__main__":
    run_deap_channel_selection()