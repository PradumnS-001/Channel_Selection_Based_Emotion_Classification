"""
DEAP dataset pipeline:
  1. Download `manh123df/deap-dataset` locally (with retry) if not present.
  2. Load verified ground-truth labels from `participant_ratings` (bypassing the
     HVHA -> 9 - x label corruption inside manh123df's .dat files) with row-alignment checks.
  3. Optionally apply a zero-phase Butterworth bandpass filter (e.g., 8th-order 4-32 Hz)
     BEFORE slicing baseline/trial and BEFORE spectral whitening.
  4. Cache Welch Hann COLA spectrally whitened subjects on disk (isolated per filter config),
     skipping `.dat` reads completely on cache hits when clean ratings are loaded.
  5. Stream each subject once in clean phase order (Whitened pass, then Raw pass — or single
     combined pass when building missing whitened caches) to precompute & cache label-agnostic
     per-trial entropy/tanh features (~2.5 MB total), making multi-seed/target sweeps instant.
  6. Perform seeded subject-wise (x, y, z) splits and save ranked electrodes to JSON/TXT.
"""

from __future__ import annotations

import json
import pickle
import re
import time
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np
import pandas as pd

import configs as cfg
import functions as fn

# =============================================================================
# DEAP-Specific Constants (kept strictly out of configs.py)
# =============================================================================
KAGGLE_DATASET = "manh123df/deap-dataset"
FS = 128
N_SUBJECTS = 32
N_TRIALS_PER_SUBJECT = 40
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

META_LABEL_COLS = {
    "valence": "Valence",
    "arousal": "Arousal",
    "dominance": "Dominance",
    "liking": "Liking",
}

T = TypeVar("T")

_RATINGS_CACHE: Dict[Path, Tuple[Optional[pd.DataFrame], str]] = {}


def _single_setting(value: Union[T, List[T], Tuple[T, ...]], name: str) -> T:
    if isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a single value when calling this helper directly.")
    return value


# Standard DEAP 32-channel order (data_preprocessed_python)
DEAP_CHANNELS: List[str] = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]


# =============================================================================
# 1. Local Discovery, Clean Ratings Loader & Retry-Safe Download
# =============================================================================
def _find_dat_dir(root: Path) -> Optional[Path]:
    """Locate directory containing s01.dat .. s32.dat under `root`."""
    if not root.exists():
        return None
    candidates = [
        root,
        root / "data_preprocessed_python",
        root / "deap-dataset" / "data_preprocessed_python",
    ]
    for cand in candidates:
        if cand.is_dir() and all((cand / f"s{i:02d}.dat").is_file() for i in range(1, N_SUBJECTS + 1)):
            return cand
    for p in root.rglob("s01.dat"):
        parent = p.parent
        if all((parent / f"s{i:02d}.dat").is_file() for i in range(1, N_SUBJECTS + 1)):
            return parent
    return None


def _find_ratings_file(raw_dir: Path, data_root: Optional[str] = None) -> Optional[Path]:
    """Locate `participant_ratings.{xls,xlsx,csv}` near `raw_dir` or under `data_root`."""
    data_root = cfg.DATA_ROOT if data_root is None else data_root
    search_roots: List[Path] = [raw_dir, raw_dir.parent]
    if raw_dir.parent.parent != raw_dir.parent:
        search_roots.append(raw_dir.parent.parent)
    for folder_name in ("DEAP", "deap"):
        search_roots.append(Path(data_root) / folder_name)

    seen = set()
    for root in search_roots:
        if not root.exists():
            continue
        resolved = root.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        for p in sorted(root.rglob("*participant_ratings*")):
            if p.is_file() and p.suffix.lower() in (".xls", ".xlsx", ".csv"):
                return p
    return None


def _load_clean_ratings_df(
    raw_dir: Path, data_root: Optional[str] = None
) -> Tuple[Optional[pd.DataFrame], str]:
    """Load and cache `participant_ratings` once per `raw_dir`."""
    key = raw_dir.resolve()
    if key in _RATINGS_CACHE:
        return _RATINGS_CACHE[key]

    ratings_path = _find_ratings_file(raw_dir, data_root=data_root)
    if ratings_path is None:
        _RATINGS_CACHE[key] = (None, "dat_pickle")
        return None, "dat_pickle"

    if ratings_path.suffix.lower() == ".csv":
        df = pd.read_csv(ratings_path)
    else:
        df = pd.read_excel(ratings_path)

    required = {"Participant_id", "Experiment_id", "Valence", "Arousal", "Dominance", "Liking"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Found ratings file `{ratings_path}`, but missing required columns: {sorted(missing)}"
        )

    source_desc = f"participant_ratings ({ratings_path.name})"
    _RATINGS_CACHE[key] = (df, source_desc)
    return df, source_desc


def _labels_from_ratings_df(
    ratings_df: pd.DataFrame, subject_id: int, target: str
) -> np.ndarray:
    """Extract clean [1, 9] labels for one subject directly from `ratings_df` (no disk I/O)."""
    sub = ratings_df[ratings_df["Participant_id"] == subject_id].sort_values("Experiment_id")
    if len(sub) != N_TRIALS_PER_SUBJECT:
        raise ValueError(
            f"Subject {subject_id}: participant_ratings has {len(sub)} rows, "
            f"expected {N_TRIALS_PER_SUBJECT}."
        )
    labels = sub[META_LABEL_COLS[target]].to_numpy(dtype=np.float64)
    if float(labels.min()) < 1.0 or float(labels.max()) > 9.0:
        raise ValueError(
            f"DEAP `{target}` labels out of official [1.0, 9.0] range: "
            f"[{labels.min():.3f}, {labels.max():.3f}] for subject {subject_id}."
        )
    return labels


def ensure_deap_raw(
    data_root: Optional[str] = None,
    max_retries: Optional[int] = None,
    retry_delay: Optional[float] = None,
) -> Path:
    """
    Return path to folder containing s01.dat..s32.dat.
    Checks local `data_root/DEAP` (and `data_root/deap`) first; downloads via kagglehub if missing.
    """
    data_root = cfg.DATA_ROOT if data_root is None else data_root
    max_retries = cfg.DOWNLOAD_MAX_RETRIES if max_retries is None else max_retries
    retry_delay = cfg.DOWNLOAD_RETRY_DELAY if retry_delay is None else retry_delay

    for folder_name in ("DEAP", "deap"):
        found = _find_dat_dir(Path(data_root) / folder_name)
        if found is not None:
            return found

    local_root = Path(data_root) / "DEAP"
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
# 2. Cache Tags, Clean Raw Loading & Zero-Redundancy Spectral Whitening Cache
# =============================================================================
def _effective_passband_hz() -> Tuple[float, float]:
    """Effective passband for STFT stopband masking (intersected with active bandpass)."""
    if cfg.USE_BANDPASS_FILTER:
        lo_bp, hi_bp = cfg.BANDPASS_HZ
        return (max(PASSBAND_HZ[0], float(lo_bp)), min(PASSBAND_HZ[1], float(hi_bp)))
    return PASSBAND_HZ


def _filter_tag() -> str:
    if cfg.USE_BANDPASS_FILTER:
        lo_bp, hi_bp = cfg.BANDPASS_HZ
        return f"bp{lo_bp:g}-{hi_bp:g}_o{cfg.BANDPASS_ORDER}"
    return "full"


def _output_filter_tag() -> str:
    return _filter_tag() if cfg.USE_BANDPASS_FILTER else "nobp"


def _weight_method_tag() -> str:
    method = cfg.END_WEIGHT_METHOD.lower()
    if method not in ("tanh", "softmax"):
        raise ValueError(
            f"Unknown END_WEIGHT_METHOD '{cfg.END_WEIGHT_METHOD}'. Choose 'tanh' or 'softmax'."
        )
    return method


def _whiten_cache_tag() -> str:
    n_fft = int(round(cfg.WHITEN_WIN_SEC * FS))
    ov = int(round(cfg.WHITEN_OVERLAP * 100))
    mask_flag = int(cfg.WHITEN_MASK_STOPBAND)
    f_lo, f_hi = _effective_passband_hz()
    return (
        f"nfft{n_fft}_ov{ov}_eps{cfg.WHITEN_EPS_SCALE}_mask{mask_flag}"
        f"_{_filter_tag()}_pb{f_lo:g}-{f_hi:g}"
    )


def _feature_params_tag() -> str:
    clip = "none" if cfg.ENTROPY_CLIP_PERCENTILE is None else f"{cfg.ENTROPY_CLIP_PERCENTILE:g}"
    return (
        f"eb{cfg.ENTROPY_BINS}_wb{cfg.WINDOW_ENTROPY_BINS}_clip{clip}"
        f"_w{cfg.END_WINDOW_SEC:g}_s{cfg.END_STRIDE_SEC:g}_t{cfg.END_WEIGHT_TEMP:g}"
        f"_wm{_weight_method_tag()}"
    )


def _raw_feature_cache_path(feature_cache_dir: Path) -> Path:
    return feature_cache_dir / f"raw_{_filter_tag()}_{_feature_params_tag()}.npz"


def _white_feature_cache_path(feature_cache_dir: Path) -> Path:
    return feature_cache_dir / f"white_{_whiten_cache_tag()}_{_feature_params_tag()}.npz"


def _extract_subject_id(dat_path: Path) -> int:
    match = re.search(r"(\d+)$", dat_path.stem)
    if not match:
        raise ValueError(f"Cannot parse numeric subject ID from filename `{dat_path.name}`.")
    return int(match.group(1))


def load_subject_raw(
    dat_path: Path,
    target: Optional[Union[str, List[str], Tuple[str, ...]]] = None,
    ratings_df: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load one DEAP subject (.dat pickle):
      - Applies optional zero-phase Butterworth bandpass (e.g., 8th-order 4-32 Hz)
        to the full 8,064-sample EEG BEFORE slicing baseline (3 s) and trial (60 s)
        to avoid boundary transients at the 3 s split.
      - Uses verified ground-truth labels from `participant_ratings` (cross-checked
        against Dominance & Liking in the .dat file) so corrupted HVHA .dat labels
        cannot contaminate experiments.

    Returns:
        trials:    (40, 32, 7680) float32
        baselines: (40, 32, 384)  float32
        labels:    (40,)          float64  (selected target column, verified in [1, 9])
    """
    target = _single_setting(cfg.TARGET if target is None else target, "TARGET")
    if target not in LABEL_COLS:
        raise ValueError(f"Unknown DEAP target '{target}'. Choose from {list(LABEL_COLS)}.")

    with open(dat_path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    eeg = np.asarray(
        raw["data"][:, :N_EEG_CHANNELS, : BASELINE_SAMPLES + TRIAL_SAMPLES],
        dtype=np.float32,
    )

    # Filter the full continuous clip BEFORE splitting baseline vs. trial
    if cfg.USE_BANDPASS_FILTER:
        lo_bp, hi_bp = cfg.BANDPASS_HZ
        eeg = fn.butterworth_filter(
            eeg,
            fs=FS,
            low_hz=lo_bp,
            high_hz=hi_bp,
            order=cfg.BANDPASS_ORDER,
        )

    baselines = eeg[:, :, :BASELINE_SAMPLES]
    trials = eeg[:, :, BASELINE_SAMPLES : BASELINE_SAMPLES + TRIAL_SAMPLES]

    dat_labels = np.asarray(raw["labels"], dtype=np.float64)

    if ratings_df is None:
        ratings_df, _ = _load_clean_ratings_df(dat_path.parent)

    if ratings_df is not None:
        sid = _extract_subject_id(dat_path)
        sub = ratings_df[ratings_df["Participant_id"] == sid].sort_values("Experiment_id")
        if len(sub) != len(dat_labels):
            raise ValueError(
                f"Subject {sid}: participant_ratings has {len(sub)} rows, expected {len(dat_labels)}."
            )
        # Verify exact row-for-row alignment via intact Dominance & Liking columns
        dom_err = float(np.max(np.abs(sub["Dominance"].to_numpy(dtype=np.float64) - dat_labels[:, 2])))
        lik_err = float(np.max(np.abs(sub["Liking"].to_numpy(dtype=np.float64) - dat_labels[:, 3])))
        if dom_err > 1e-4 or lik_err > 1e-4:
            raise ValueError(
                f"Subject {sid}: participant_ratings misaligned with `{dat_path.name}` "
                f"(max Dominance diff={dom_err:.6f}, max Liking diff={lik_err:.6f})."
            )
        labels = sub[META_LABEL_COLS[target]].to_numpy(dtype=np.float64)
    else:
        labels = dat_labels[:, LABEL_COLS[target]]
        if float(dat_labels[:, :2].min()) < 1.0:
            raise RuntimeError(
                f"Detected corrupted Valence/Arousal labels (< 1.0) in `{dat_path.name}` "
                "(known HVHA -> 9 - x bug in `manh123df/deap-dataset`), and no "
                "`participant_ratings.{xls,xlsx,csv}` file was found to recover clean labels. "
                "Place `participant_ratings.xls` inside your DEAP folder or use official QMUL .dat files."
            )

    if float(labels.min()) < 1.0 or float(labels.max()) > 9.0:
        raise ValueError(
            f"DEAP `{target}` labels out of official [1.0, 9.0] range: "
            f"[{labels.min():.3f}, {labels.max():.3f}] in `{dat_path.name}`."
        )

    return trials, baselines, labels


def _whiten_and_save_subject(
    trials: np.ndarray,
    baselines: np.ndarray,
    cache_file: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Whiten one subject's `(trials, baselines)` and persist to `cache_file`."""
    n_fft = int(round(cfg.WHITEN_WIN_SEC * FS))
    passband = _effective_passband_hz() if cfg.WHITEN_MASK_STOPBAND else None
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

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, trials=trials_white, baselines=baselines_white)
    return trials_white, baselines_white


def load_or_whiten_subject(
    subject_id: int,
    raw_dir: Path,
    cache_dir: Path,
    whitened: bool = False,
    target: Optional[Union[str, List[str], Tuple[str, ...]]] = None,
    ratings_df: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load a single subject's EEG either raw (with optional bandpass) or frequency-whitened.
    On a whitened cache hit, checks the `.npz` cache FIRST and pulls labels from
    `ratings_df` without ever opening the ~98 MB `.dat` file from disk.
    """
    target = _single_setting(cfg.TARGET if target is None else target, "TARGET")
    if target not in LABEL_COLS:
        raise ValueError(f"Unknown DEAP target '{target}'. Choose from {list(LABEL_COLS)}.")

    dat_path = raw_dir / f"s{subject_id:02d}.dat"
    if not whitened:
        return load_subject_raw(dat_path, target=target, ratings_df=ratings_df)

    tag = _whiten_cache_tag()
    cache_file = cache_dir / tag / f"s{subject_id:02d}.npz"

    if ratings_df is None:
        ratings_df, _ = _load_clean_ratings_df(raw_dir)

    # Fast cache-hit path: never touch `.dat` when clean ratings are available
    if cache_file.is_file():
        if ratings_df is not None:
            labels = _labels_from_ratings_df(ratings_df, subject_id, target)
        else:
            with open(dat_path, "rb") as f:
                raw = pickle.load(f, encoding="latin1")
            dat_labels = np.asarray(raw["labels"], dtype=np.float64)
            if float(dat_labels[:, :2].min()) < 1.0:
                raise RuntimeError(
                    f"Detected corrupted Valence/Arousal labels (< 1.0) in `{dat_path.name}` "
                    "and no `participant_ratings` file was found."
                )
            labels = dat_labels[:, LABEL_COLS[target]]
        with np.load(cache_file) as data:
            return data["trials"], data["baselines"], labels

    # Cache miss: load raw once (also verifies ratings alignment), whiten, and save
    trials, baselines, labels = load_subject_raw(dat_path, target=target, ratings_df=ratings_df)
    trials_white, baselines_white = _whiten_and_save_subject(trials, baselines, cache_file)
    return trials_white, baselines_white, labels


def load_subjects_bundle(
    subject_ids: Sequence[int],
    raw_dir: Path,
    cache_dir: Path,
    whitened: bool = False,
    target: Optional[Union[str, List[str], Tuple[str, ...]]] = None,
    ratings_df: Optional[pd.DataFrame] = None,
) -> Dict[str, np.ndarray]:
    """
    Blockable loader: returns pooled waveform arrays for a given list of subjects
    (useful for downstream neural network training / dataloaders).
    """
    target = _single_setting(cfg.TARGET if target is None else target, "TARGET")
    if ratings_df is None:
        ratings_df, _ = _load_clean_ratings_df(raw_dir)

    all_trials, all_bases, all_labels, all_sids = [], [], [], []
    for sid in subject_ids:
        tr, ba, lb = load_or_whiten_subject(
            sid,
            raw_dir=raw_dir,
            cache_dir=cache_dir,
            whitened=whitened,
            target=target,
            ratings_df=ratings_df,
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
# 3. Phase-Ordered Precomputation & Disk Caching of Entropy Features (~2.5 MB)
# =============================================================================
def _load_feature_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in ("subject_ids", "full_entropy", "trial_delta", "trial_var", "trial_weight")}


def _save_feature_npz(path: Path, feats: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **feats)


def _concat_subject_features(
    per_subject: List[Dict[str, np.ndarray]], subject_ids: Sequence[int]
) -> Dict[str, np.ndarray]:
    return {
        "subject_ids": np.concatenate(
            [np.full(f["full_entropy"].shape[0], sid, dtype=np.int32) for f, sid in zip(per_subject, subject_ids)]
        ),
        "full_entropy": np.concatenate([f["full_entropy"] for f in per_subject], axis=0),
        "trial_delta": np.concatenate([f["trial_delta"] for f in per_subject], axis=0),
        "trial_var": np.concatenate([f["trial_var"] for f in per_subject], axis=0),
        "trial_weight": np.concatenate([f["trial_weight"] for f in per_subject], axis=0),
    }


def _load_all_subject_labels(
    raw_dir: Path,
    targets: Sequence[str],
    ratings_df: Optional[pd.DataFrame],
) -> Dict[str, np.ndarray]:
    """Load clean `(1280,)` label vectors for every requested target once."""
    all_subjects = list(range(1, N_SUBJECTS + 1))
    if ratings_df is not None:
        return {
            t: np.concatenate([_labels_from_ratings_df(ratings_df, sid, t) for sid in all_subjects])
            for t in targets
        }

    per_target: Dict[str, List[np.ndarray]] = {t: [] for t in targets}
    for sid in all_subjects:
        dat_path = raw_dir / f"s{sid:02d}.dat"
        with open(dat_path, "rb") as f:
            raw = pickle.load(f, encoding="latin1")
        dat_labels = np.asarray(raw["labels"], dtype=np.float64)
        if float(dat_labels[:, :2].min()) < 1.0:
            raise RuntimeError(
                f"Detected corrupted Valence/Arousal labels (< 1.0) in `{dat_path.name}` "
                "and no `participant_ratings` file was found."
            )
        for t in targets:
            per_target[t].append(dat_labels[:, LABEL_COLS[t]])
    return {t: np.concatenate(chunks) for t, chunks in per_target.items()}


def ensure_precomputed_deap_features(
    raw_dir: Path,
    whiten_cache_dir: Path,
    feature_cache_dir: Path,
    ratings_df: Optional[pd.DataFrame],
    use_feature_cache: Optional[bool] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Build/load `(1280, 32)` entropy + tanh feature matrices for all 32 subjects
    with minimal disk I/O and clean phase separation:
      - If feature caches exist: opens ZERO `.dat` files and ZERO waveform `.npz` files
        (only verifies whitened waveform cache existence via stat checks).
      - If any whitened waveform `.npz` is missing: streams those `.dat` files ONCE,
        doing bandpass -> raw features (if needed) -> whiten+save -> whitened features
        in a single pass (never opening `.dat` twice or re-reading newly saved `.npz`).
      - If all whitened `.npz` files already exist: runs two clean sequential phases —
        Phase 1 opens all whitened `.npz` files and computes whitened features;
        Phase 2 opens all raw `.dat` files and computes raw features.
    """
    use_cache = cfg.USE_FEATURE_CACHE if use_feature_cache is None else use_feature_cache
    all_subjects = list(range(1, N_SUBJECTS + 1))

    sub_whiten_dir = whiten_cache_dir / _whiten_cache_tag()
    raw_feat_path = _raw_feature_cache_path(feature_cache_dir)
    white_feat_path = _white_feature_cache_path(feature_cache_dir)

    feat_kwargs: Dict[str, Any] = dict(
        fs=FS,
        entropy_bins=cfg.ENTROPY_BINS,
        window_entropy_bins=cfg.WINDOW_ENTROPY_BINS,
        clip_percentile=cfg.ENTROPY_CLIP_PERCENTILE,
        end_window_sec=cfg.END_WINDOW_SEC,
        end_stride_sec=cfg.END_STRIDE_SEC,
        end_temp=cfg.END_WEIGHT_TEMP,
        end_weight_method=cfg.END_WEIGHT_METHOD,
    )

    need_raw_feats = not (use_cache and raw_feat_path.is_file())
    need_white_feats = not (use_cache and white_feat_path.is_file())
    missing_whiten_sids = [
        sid for sid in all_subjects if not (sub_whiten_dir / f"s{sid:02d}.npz").is_file()
    ]

    # Fast path: both feature caches exist AND all 32 whitened waveform caches exist
    if not need_raw_feats and not need_white_feats and not missing_whiten_sids:
        print(
            f"[DEAP] Loaded cached features (0 waveform reads):\n"
            f"  - {white_feat_path.name}\n"
            f"  - {raw_feat_path.name}"
        )
        return _load_feature_npz(raw_feat_path), _load_feature_npz(white_feat_path)

    raw_per_sub: List[Optional[Dict[str, np.ndarray]]] = [None] * N_SUBJECTS
    white_per_sub: List[Optional[Dict[str, np.ndarray]]] = [None] * N_SUBJECTS

    # Case A: Some whitened waveform .npz files are missing -> build them in a single `.dat` pass
    # (and reuse the in-memory arrays immediately for any needed raw/whitened features!)
    if missing_whiten_sids:
        print(
            f"[DEAP] Building {len(missing_whiten_sids)}/{N_SUBJECTS} missing whitened cache(s) "
            f"(`{_whiten_cache_tag()}`) in single-open pass..."
        )
        for sid in missing_whiten_sids:
            dat_path = raw_dir / f"s{sid:02d}.dat"
            cache_file = sub_whiten_dir / f"s{sid:02d}.npz"
            tr_raw, ba_raw, _ = load_subject_raw(dat_path, target="valence", ratings_df=ratings_df)
            if need_raw_feats:
                raw_per_sub[sid - 1] = fn.compute_channel_selection_features(
                    tr_raw, ba_raw, **feat_kwargs
                )
            tr_w, ba_w = _whiten_and_save_subject(tr_raw, ba_raw, cache_file)
            if need_white_feats:
                white_per_sub[sid - 1] = fn.compute_channel_selection_features(
                    tr_w, ba_w, **feat_kwargs
                )

    # Phase 1 (Whitened): finish any remaining subjects from cached whitened `.npz` only
    if need_white_feats:
        rem_white = [sid for sid in all_subjects if white_per_sub[sid - 1] is None]
        if rem_white:
            print(
                f"[DEAP] [Phase 1/2: WHITENED] Extracting features for {len(rem_white)} subject(s) "
                f"from `{_whiten_cache_tag()}`..."
            )
            for sid in rem_white:
                cache_file = sub_whiten_dir / f"s{sid:02d}.npz"
                with np.load(cache_file) as data:
                    tr_w, ba_w = data["trials"], data["baselines"]
                white_per_sub[sid - 1] = fn.compute_channel_selection_features(
                    tr_w, ba_w, **feat_kwargs
                )
        white_feats = _concat_subject_features(white_per_sub, all_subjects)  # type: ignore[arg-type]
        if use_cache:
            _save_feature_npz(white_feat_path, white_feats)
            print(f"[DEAP] Saved whitened feature cache -> {white_feat_path}")
    else:
        white_feats = _load_feature_npz(white_feat_path)
        print(f"[DEAP] Loaded whitened feature cache -> {white_feat_path.name}")

    # Phase 2 (Raw): finish any remaining subjects from raw `.dat` only
    if need_raw_feats:
        rem_raw = [sid for sid in all_subjects if raw_per_sub[sid - 1] is None]
        if rem_raw:
            print(
                f"[DEAP] [Phase 2/2: RAW] Extracting features for {len(rem_raw)} subject(s) "
                f"(filter={_filter_tag()})..."
            )
            for sid in rem_raw:
                dat_path = raw_dir / f"s{sid:02d}.dat"
                tr_raw, ba_raw, _ = load_subject_raw(dat_path, target="valence", ratings_df=ratings_df)
                raw_per_sub[sid - 1] = fn.compute_channel_selection_features(
                    tr_raw, ba_raw, **feat_kwargs
                )
        raw_feats = _concat_subject_features(raw_per_sub, all_subjects)  # type: ignore[arg-type]
        if use_cache:
            _save_feature_npz(raw_feat_path, raw_feats)
            print(f"[DEAP] Saved raw feature cache -> {raw_feat_path}")
    else:
        raw_feats = _load_feature_npz(raw_feat_path)
        print(f"[DEAP] Loaded raw feature cache -> {raw_feat_path.name}")

    return raw_feats, white_feats


# =============================================================================
# 4. Blockable Label Pipeline (Easy to Import & Plot Pooled Labels)
# =============================================================================
def prepare_labels_block(
    raw_labels: np.ndarray,
    subject_ids: np.ndarray,
    label_mode: Optional[Union[str, List[str], Tuple[str, ...]]] = None,
    dead_zone: Optional[Tuple[float, float]] = None,
    fixed_threshold: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Modular label processing block so you can inspect/plot pooled labels
    before and after per-subject normalization or dead-zone filtering.
    """
    label_mode = _single_setting(
        cfg.LABEL_MODE if label_mode is None else label_mode, "LABEL_MODE"
    )
    fixed_threshold = cfg.FIXED_THRESHOLD if fixed_threshold is None else fixed_threshold
    z_labels = fn.normalize_labels_per_subject(raw_labels, subject_ids)

    if label_mode == "zscore":
        dz = cfg.DEAD_ZONE if dead_zone is None else dead_zone
        binary, valid_mask = fn.binarize_labels(
            z_labels, threshold=0.0, dead_zone=dz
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
# 5. Saving Electrode Results (JSON + Readable TXT)
# =============================================================================
def save_electrode_results(
    payload: Dict,
    output_root: Optional[str] = None,
    target: Optional[Union[str, List[str], Tuple[str, ...]]] = None,
    seed: Optional[Union[int, List[Optional[int]], Tuple[Optional[int], ...]]] = None,
) -> Tuple[Path, Path]:
    """Save channel selection rankings & split metadata to JSON and TXT."""
    output_root = cfg.OUTPUT_ROOT if output_root is None else output_root
    meta = payload["meta"]
    target_val = _single_setting(meta["target"] if target is None else target, "TARGET")
    seed_val = _single_setting(meta["seed"] if seed is None else seed, "SEED")
    out_dir = Path(output_root) / "deap"
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_tag = f"seed{seed_val}" if seed_val is not None else f"rand_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    stem = (
        f"deap_channels_{target_val}_{meta['label_mode']}_b{cfg.ENTROPY_BINS}_"
        f"{_output_filter_tag()}_wm{_weight_method_tag()}_{seed_tag}"
    )
    json_path = out_dir / f"{stem}.json"
    txt_path = out_dir / f"{stem}.txt"

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(payload, jf, indent=2)

    lines = [
        f"DEAP Channel Selection Summary | Target: {target_val} | Seed: {seed_val}",
        f"Label Source: {meta['label_source']} | Filter: {meta['filter_tag']} (Passband: {meta['effective_passband_hz']} Hz)",
        f"Window Weight Method: {meta['end_weight_method']}",
        f"Label Mode: {meta['label_mode']} | Dead Zone: {meta['dead_zone']}",
        f"Train Subjects ({len(payload['splits']['train'])}): {payload['splits']['train']}",
        f"Val Subjects   ({len(payload['splits']['val'])}): {payload['splits']['val']}",
        f"Test Subjects  ({len(payload['splits']['test'])}): {payload['splits']['test']}",
        f"Valid Train Trials: {meta['n_valid_train_trials']} / {meta['n_total_train_trials']}",
        f"High/Low Train Trials: {meta['n_high_train']} / {meta['n_low_train']}",
        "=" * 78,
    ]
    for mode_name in ("raw", "whitened"):
        lines.append(f"\n[{mode_name.upper()} INPUT]")
        for sel_name, info in payload["channel_selection"][mode_name].items():
            top_str = ", ".join(
                f"{ch}({sc:.4f})" for ch, sc in zip(info["top_names"], info["top_scores"])
            )
            lines.append(f"  {sel_name:<15s} Top-{info['top_k']}: {top_str}")

    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, txt_path


# =============================================================================
# 6. End-to-End Entry Point (Single Run or Multi-Seed/Mode/Target Sweep)
# =============================================================================
def _score_deap_split(
    target: str,
    label_mode: str,
    seed: Optional[int],
    raw_feats: Dict[str, np.ndarray],
    white_feats: Dict[str, np.ndarray],
    all_labels: np.ndarray,
    label_source: str,
    save_individual: bool = True,
) -> Dict:
    all_subjects = list(range(1, N_SUBJECTS + 1))
    splits = fn.split_groups(all_subjects, split=cfg.SPLIT, seed=seed)
    train_sids = splits["train"]

    sids_all = raw_feats["subject_ids"]
    train_idx = np.concatenate([np.flatnonzero(sids_all == sid) for sid in train_sids])

    train_sids_arr = sids_all[train_idx]
    train_raw_labels = all_labels[train_idx]

    effective_dead_zone = cfg.DEAD_ZONE if label_mode == "zscore" else None
    label_info = prepare_labels_block(
        train_raw_labels,
        train_sids_arr,
        label_mode=label_mode,
        dead_zone=effective_dead_zone,
        fixed_threshold=cfg.FIXED_THRESHOLD,
    )
    valid = label_info["valid_mask"]
    y_train = label_info["binary"][valid]
    sel_idx = train_idx[valid]

    print(
        f"[DEAP] Seed={seed} | Mode='{label_mode}' | Target='{target}' | "
        f"Valid: {int(valid.sum())}/{len(valid)} "
        f"(High={int((y_train == 1).sum())}, Low={int((y_train == 0).sum())})"
    )

    score_kwargs = dict(
        selectors=cfg.CHANNEL_SELECTORS,
        channel_names=DEAP_CHANNELS,
        top_k=cfg.TOP_K_CHANNELS,
        use_within_trial_var=cfg.FISHER_USE_WITHIN_VAR,
    )

    white_selection = fn.run_channel_selection_from_precomputed(
        labels=y_train,
        full_entropy=white_feats["full_entropy"][sel_idx],
        weighted_stats=(
            white_feats["trial_delta"][sel_idx],
            white_feats["trial_var"][sel_idx],
            white_feats["trial_weight"][sel_idx],
        ),
        **score_kwargs,
    )

    raw_selection = fn.run_channel_selection_from_precomputed(
        labels=y_train,
        full_entropy=raw_feats["full_entropy"][sel_idx],
        weighted_stats=(
            raw_feats["trial_delta"][sel_idx],
            raw_feats["trial_var"][sel_idx],
            raw_feats["trial_weight"][sel_idx],
        ),
        **score_kwargs,
    )

    payload = {
        "meta": {
            "dataset": "deap",
            "kaggle_source": KAGGLE_DATASET,
            "label_source": label_source,
            "target": target,
            "seed": seed,
            "split_config": list(cfg.SPLIT),
            "label_mode": label_mode,
            "dead_zone": list(effective_dead_zone) if effective_dead_zone is not None else None,
            "fixed_threshold": cfg.FIXED_THRESHOLD,
            "use_bandpass_filter": cfg.USE_BANDPASS_FILTER,
            "bandpass_hz": list(cfg.BANDPASS_HZ) if cfg.USE_BANDPASS_FILTER else None,
            "bandpass_order": cfg.BANDPASS_ORDER if cfg.USE_BANDPASS_FILTER else None,
            "filter_tag": _filter_tag(),
            "effective_passband_hz": list(_effective_passband_hz()),
            "whiten_cache_tag": _whiten_cache_tag(),
            "entropy_bins": cfg.ENTROPY_BINS,
            "window_entropy_bins": cfg.WINDOW_ENTROPY_BINS,
            "end_window_sec": cfg.END_WINDOW_SEC,
            "end_stride_sec": cfg.END_STRIDE_SEC,
            "end_weight_temp": cfg.END_WEIGHT_TEMP,
            "end_weight_method": cfg.END_WEIGHT_METHOD,
            "fisher_use_within_var": cfg.FISHER_USE_WITHIN_VAR,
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

    if save_individual:
        json_path, txt_path = save_electrode_results(
            payload, output_root=cfg.OUTPUT_ROOT, target=target, seed=seed
        )
        print(f"[DEAP] Saved results to:\n  - {json_path}\n  - {txt_path}")
    return payload


def run_deap_channel_selection() -> Union[Dict, List[Dict]]:
    targets = list(cfg.TARGET) if isinstance(cfg.TARGET, (list, tuple)) else [cfg.TARGET]
    label_modes = (
        list(cfg.LABEL_MODE)
        if isinstance(cfg.LABEL_MODE, (list, tuple))
        else [cfg.LABEL_MODE]
    )
    seeds = list(cfg.SEED) if isinstance(cfg.SEED, (list, tuple)) else [cfg.SEED]

    if not targets or not label_modes or not seeds:
        raise ValueError("TARGET, LABEL_MODE, and SEED lists or tuples must not be empty.")

    t0 = time.perf_counter()
    raw_dir = ensure_deap_raw()
    ratings_df, label_source = _load_clean_ratings_df(raw_dir)
    whiten_cache_dir = Path(cfg.DATA_ROOT) / "deap" / "whitened_cache"
    feature_cache_dir = Path(cfg.DATA_ROOT) / "deap" / "feature_cache"
    print(f"[DEAP] Using raw data from: {raw_dir} | Labels: {label_source} | Filter: {_filter_tag()}")

    # Precompute/load all 32 subjects' features ONCE before running any split/target sweep
    raw_feats, white_feats = ensure_precomputed_deap_features(
        raw_dir=raw_dir,
        whiten_cache_dir=whiten_cache_dir,
        feature_cache_dir=feature_cache_dir,
        ratings_df=ratings_df,
    )
    labels_by_target = _load_all_subject_labels(raw_dir, targets=targets, ratings_df=ratings_df)

    is_batch = any(
        isinstance(value, (list, tuple))
        for value in (cfg.SEED, cfg.LABEL_MODE, cfg.TARGET)
    )
    if not is_batch:
        payload = _score_deap_split(
            target=targets[0],
            label_mode=label_modes[0],
            seed=seeds[0],
            raw_feats=raw_feats,
            white_feats=white_feats,
            all_labels=labels_by_target[targets[0]],
            label_source=label_source,
            save_individual=True,
        )
        print(f"[DEAP] Completed in {time.perf_counter() - t0:.2f}s.")
        return payload

    payloads = [
        _score_deap_split(
            target=target,
            label_mode=label_mode,
            seed=seed,
            raw_feats=raw_feats,
            white_feats=white_feats,
            all_labels=labels_by_target[target],
            label_source=label_source,
            save_individual=False,
        )
        for seed, label_mode, target in product(seeds, label_modes, targets)
    ]

    output_path = (
        Path(cfg.OUTPUT_ROOT)
        / "deap"
        / f"results_{_output_filter_tag()}_wm{_weight_method_tag()}.txt"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"DEAP Channel Selection Results | Filter: {_filter_tag()} | "
        f"Weight Method: {_weight_method_tag()} | Passband: {_effective_passband_hz()} Hz"
    ]
    for index, payload in enumerate(payloads, start=1):
        meta = payload["meta"]
        lines.extend(
            [
                "",
                "=" * 78,
                (
                    f"RUN {index} | Seed: {meta['seed']} | "
                    f"Label Mode: {meta['label_mode']} | Target: {meta['target']}"
                ),
                f"Label Source: {meta['label_source']} | Dead Zone: {meta['dead_zone']}",
                "=" * 78,
            ]
        )
        lines.extend(
            [
                f"Train Subjects ({len(payload['splits']['train'])}): {payload['splits']['train']}",
                f"Val Subjects   ({len(payload['splits']['val'])}): {payload['splits']['val']}",
                f"Test Subjects  ({len(payload['splits']['test'])}): {payload['splits']['test']}",
                f"Valid Train Trials: {meta['n_valid_train_trials']} / {meta['n_total_train_trials']}",
                f"High/Low Train Trials: {meta['n_high_train']} / {meta['n_low_train']}",
                "-" * 78,
            ]
        )
        for mode_name in ("raw", "whitened"):
            lines.append(f"\n[{mode_name.upper()} INPUT]")
            for selector_name, info in payload["channel_selection"][mode_name].items():
                top_str = ", ".join(
                    f"{channel}({score:.4f})"
                    for channel, score in zip(info["top_names"], info["top_scores"])
                )
                lines.append(f"  {selector_name:<15s} Top-{info['top_k']}: {top_str}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[DEAP] Saved combined results to:\n  - {output_path}\n"
        f"[DEAP] Completed {len(payloads)} runs in {time.perf_counter() - t0:.2f}s."
    )
    return payloads


if __name__ == "__main__":
    run_deap_channel_selection()