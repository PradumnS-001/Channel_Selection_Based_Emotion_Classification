"""
DEAP Data Processing, Caching, Ordinal Pair Analysis & PyTorch DataLoader Builder.

Responsibilities:
  1. Ensure DEAP raw data, clean `participant_ratings`, whitened caches, and channel-
     selection feature caches exist (automatically invoking `deap.py` helpers if absent).
  2. Cache processed/normalized per-subject float32 waveforms on disk for fast reloads.
  3. Build subject-wise `(train, val, test)` splits or K-fold CV splits and resolve
     all 7 channel modes strictly on training subjects.
  4. Print total valid ordinal pair combinations across score-difference thresholds
     so `ORDINAL_MIN_DIFF` in `configs.py` can be inspected and tuned before training.
  5. Construct Stage 1 (ordinal) and Stage 2 (binary) PyTorch DataLoaders.

Run standalone (`python dataset.py`) to build caches and inspect valid pair counts.
"""

from __future__ import annotations

import gc
import time
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import configs as cfg
import deap
import functions as fn

DEFAULT_DIFF_THRESHOLDS: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


# =============================================================================
# 1. Subject-Wise Splitting & Channel Mode Resolution
# =============================================================================
def build_subject_splits(
    all_subjects: Sequence[int],
    seed: Optional[int],
    cv_folds: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Return a list of split dicts `{fold, seed, train, val, test}`:
      - `cv_folds is None`: single subject-wise `(train, val, test)` split using `cfg.SPLIT`.
      - `cv_folds = K`: K non-overlapping test folds (size N/K), next cyclic fold as val,
                        remaining K-2 folds as train.
    """
    subjects = list(all_subjects)
    if cv_folds is None:
        sp = fn.split_groups(subjects, split=cfg.SPLIT, seed=seed)
        return [{"fold": 0, "seed": seed, "train": sp["train"], "val": sp["val"], "test": sp["test"]}]

    k = int(cv_folds)
    if k < 3 or k > len(subjects):
        raise ValueError(f"CV_FOLDS={k} must be between 3 and N_subjects={len(subjects)}.")

    rng = fn.set_seed(seed)
    perm = [subjects[i] for i in rng.permutation(len(subjects))]
    fold_bins = [list(arr) for arr in np.array_split(perm, k)]

    splits = []
    for f_idx in range(k):
        test_sids = [int(s) for s in fold_bins[f_idx]]
        val_sids = [int(s) for s in fold_bins[(f_idx + 1) % k]]
        train_sids = [
            int(s)
            for j in range(k)
            if j not in (f_idx, (f_idx + 1) % k)
            for s in fold_bins[j]
        ]
        splits.append(
            {"fold": f_idx, "seed": seed, "train": train_sids, "val": val_sids, "test": test_sids}
        )
    return splits


def resolve_channel_mode(
    mode: str,
    train_sids: Sequence[int],
    feats_all: Dict[str, np.ndarray],
    all_raw_labels: np.ndarray,
    label_mode: str,
    seed: Optional[int],
    fold_idx: int,
) -> Optional[List[int]]:
    """
    Resolve channel indices for one of the 7 modes strictly on `train_sids`:
      - 'all32'        -> [0, ..., 31]
      - 'en', 'end', 'end_weighted' -> Top-K from precomputed train-subject features
      - 'gumbel'       -> None (all 32 fed into GumbelChannelSelector; K discovered in Stage 1)
      - 'random_1/2'   -> deterministic random K distinct channels (random_2 != random_1)
    """
    m = mode.lower()
    n_ch = deap.N_EEG_CHANNELS
    k = cfg.TOP_K_CHANNELS

    if m == "all32":
        return list(range(n_ch))
    if m == "gumbel":
        return None
    if m in ("en", "end", "end_weighted", "fisher", "fisher_weighted"):
        sids_all = feats_all["subject_ids"]
        train_idx = np.concatenate([np.flatnonzero(sids_all == sid) for sid in train_sids])
        dz = cfg.DEAD_ZONE if label_mode == "zscore" else None
        lbl_info = deap.prepare_labels_block(
            all_raw_labels[train_idx],
            sids_all[train_idx],
            label_mode=label_mode,
            dead_zone=dz,
            fixed_threshold=cfg.FIXED_THRESHOLD,
        )
        valid = lbl_info["valid_mask"]
        y_tr = lbl_info["binary"][valid]
        sel_idx = train_idx[valid]
        res = fn.run_channel_selection_from_precomputed(
            labels=y_tr,
            selectors=(m,),
            full_entropy=feats_all["full_entropy"][sel_idx],
            weighted_stats=(
                feats_all["trial_delta"][sel_idx],
                feats_all["trial_var"][sel_idx],
                feats_all["trial_weight"][sel_idx],
            ),
            channel_names=deap.DEAP_CHANNELS,
            top_k=k,
            use_within_trial_var=cfg.FISHER_USE_WITHIN_VAR,
        )
        return list(res[m]["top_indices"])
    if m in ("random_1", "random_2"):
        base_seed = 0 if seed is None else int(seed)
        rng1 = np.random.default_rng(base_seed * 1009 + fold_idx * 37 + 1)
        ch1 = sorted(rng1.choice(n_ch, size=k, replace=False).tolist())
        if m == "random_1":
            return ch1
        rng2 = np.random.default_rng(base_seed * 1009 + fold_idx * 37 + 2)
        ch2 = sorted(rng2.choice(n_ch, size=k, replace=False).tolist())
        while ch2 == ch1:
            ch2 = sorted(rng2.choice(n_ch, size=k, replace=False).tolist())
        return ch2

    raise ValueError(f"Unknown channel mode '{mode}'.")


# =============================================================================
# 2. Normalization & Disk-Cached Waveform Store (Auto-Runs DEAP Pipeline First)
# =============================================================================
def normalize_trials_and_baselines(
    trials: np.ndarray,
    baselines: np.ndarray,
    eps: float = 1e-6,
    stats: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply one z-score across all trials, channels, and time points.
    If `stats` is provided, reuse its training-set `(mean, std)`; otherwise,
    fit statistics from `trials`. Apply the same statistics to paired baselines.
    """
    if stats is None:
        mu = trials.mean()
        sd = trials.std()
    else:
        mu, sd = stats
    sd = sd + eps
    tr_norm = ((trials - mu) / sd).astype(np.float32, copy=False)
    ba_norm = ((baselines - mu) / sd).astype(np.float32, copy=False)
    return tr_norm, ba_norm


def _dataloader_cache_tag(input_mode: str, normalize_zscore: bool) -> str:
    mode = input_mode.lower()
    if mode == "whitened":
        base_tag = f"white_{deap._whiten_cache_tag()}"
    elif mode == "raw":
        base_tag = f"raw_{deap._filter_tag()}"
    else:
        raise ValueError(f"Unknown TRAIN_INPUT_MODE '{input_mode}'. Use 'raw' or 'whitened'.")
    return f"{base_tag}_znorm{int(bool(normalize_zscore))}"


def prepare_deap_context(targets: Sequence[str]) -> Dict[str, Any]:
    """
    Ensure DEAP raw files, clean labels, whitened caches, and channel-selection
    feature caches exist on disk (running DEAP preparation first if missing).
    """
    raw_dir = deap.ensure_deap_raw()
    ratings_df, label_source = deap._load_clean_ratings_df(raw_dir)
    whiten_cache_dir = Path(cfg.DATA_ROOT) / "deap" / "whitened_cache"
    feature_cache_dir = Path(cfg.DATA_ROOT) / "deap" / "feature_cache"
    dl_cache_dir = Path(cfg.DATA_ROOT) / "deap" / "dataloader_cache"

    raw_feats, white_feats = deap.ensure_precomputed_deap_features(
        raw_dir=raw_dir,
        whiten_cache_dir=whiten_cache_dir,
        feature_cache_dir=feature_cache_dir,
        ratings_df=ratings_df,
    )
    labels_by_target = deap._load_all_subject_labels(raw_dir, targets=targets, ratings_df=ratings_df)

    return {
        "raw_dir": raw_dir,
        "ratings_df": ratings_df,
        "label_source": label_source,
        "whiten_cache_dir": whiten_cache_dir,
        "feature_cache_dir": feature_cache_dir,
        "dataloader_cache_dir": dl_cache_dir,
        "raw_feats": raw_feats,
        "white_feats": white_feats,
        "labels_by_target": labels_by_target,
        "all_subjects": list(range(1, deap.N_SUBJECTS + 1)),
        "all_subject_ids": raw_feats["subject_ids"],
    }


def load_or_build_waveform_store(
    context: Dict[str, Any],
    input_mode: str,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """
    Load all subjects' `(trials, baselines)` float32 arrays into RAM, using disk caches:
      - If `input_mode == 'whitened'`: reads directly from `deap.py`'s existing
        whitened `.npz` cache (no duplicate files on disk).
      - Otherwise, builds/loads processed float32 `.npz` files under
        `data/deap/dataloader_cache/<tag>/` so `.dat` unpickling and filtering happen once.

    Z-score statistics are fitted after splitting, using only training trials.
    """
    mode = input_mode.lower()
    if mode not in ("raw", "whitened"):
        raise ValueError(f"Unknown TRAIN_INPUT_MODE '{input_mode}'. Use 'raw' or 'whitened'.")

    is_whitened = mode == "whitened"
    reuse_deap_whiten_cache = is_whitened

    tag = _dataloader_cache_tag(mode, False)
    sub_cache_dir = context["dataloader_cache_dir"] / tag

    store: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    built_count = 0

    for sid in context["all_subjects"]:
        if reuse_deap_whiten_cache:
            tr, ba, _ = deap.load_or_whiten_subject(
                sid,
                raw_dir=context["raw_dir"],
                cache_dir=context["whiten_cache_dir"],
                whitened=True,
                target="valence",
                ratings_df=context["ratings_df"],
            )
            store[sid] = (
                np.ascontiguousarray(tr, dtype=np.float32),
                np.ascontiguousarray(ba, dtype=np.float32),
            )
            continue

        cache_file = sub_cache_dir / f"s{sid:02d}.npz"
        if cache_file.is_file():
            with np.load(cache_file) as data:
                store[sid] = (
                    np.ascontiguousarray(data["trials"], dtype=np.float32),
                    np.ascontiguousarray(data["baselines"], dtype=np.float32),
                )
            continue

        tr, ba, _ = deap.load_or_whiten_subject(
            sid,
            raw_dir=context["raw_dir"],
            cache_dir=context["whiten_cache_dir"],
            whitened=is_whitened,
            target="valence",
            ratings_df=context["ratings_df"],
        )
        tr = np.ascontiguousarray(tr, dtype=np.float32)
        ba = np.ascontiguousarray(ba, dtype=np.float32)

        sub_cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, trials=tr, baselines=ba)
        store[sid] = (tr, ba)
        built_count += 1

    if reuse_deap_whiten_cache:
        print(f"[DATA] Loaded {len(store)} whitened subjects from DEAP cache (`{deap._whiten_cache_tag()}`).")
    elif built_count > 0:
        print(f"[DATA] Built & cached {built_count}/{len(store)} processed subjects -> `{sub_cache_dir}`.")
    else:
        print(f"[DATA] Loaded {len(store)} cached processed subjects from `{sub_cache_dir}`.")

    return store


def gather_split_arrays(
    waveform_store: Dict[int, Tuple[np.ndarray, np.ndarray]],
    all_raw_labels: np.ndarray,
    all_subject_ids: np.ndarray,
    sids: Sequence[int],
    label_mode: str,
) -> Dict[str, np.ndarray]:
    """Assemble `(trials, baselines, raw_labels, binary_labels, subject_ids)` for a subject list."""
    trials = np.concatenate([waveform_store[sid][0] for sid in sids], axis=0)
    baselines = np.concatenate([waveform_store[sid][1] for sid in sids], axis=0)
    idx = np.concatenate([np.flatnonzero(all_subject_ids == sid) for sid in sids])
    raw_labels = all_raw_labels[idx]
    sid_arr = all_subject_ids[idx]

    dz = cfg.DEAD_ZONE if label_mode == "zscore" else None
    lbl_info = deap.prepare_labels_block(
        raw_labels,
        sid_arr,
        label_mode=label_mode,
        dead_zone=dz,
        fixed_threshold=cfg.FIXED_THRESHOLD,
    )
    valid = lbl_info["valid_mask"]
    return {
        "trials": trials[valid],
        "baselines": baselines[valid],
        "raw_labels": raw_labels[valid],
        "binary_labels": lbl_info["binary"][valid],
        "subject_ids": sid_arr[valid],
    }


# =============================================================================
# 3. Ordinal Pair Combination Analysis Across Difference Thresholds
# =============================================================================
def summarize_ordinal_pair_thresholds(
    raw_labels: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_DIFF_THRESHOLDS,
    active_min_diff: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Count exact valid ordered pairs `(i, j)` for each difference threshold `d`:
      - For `d == 0.0`: strictly `y_i > y_j` (all non-tied ordered pairs)
      - For `d >  0.0`: `y_i - y_j >= d`
    """
    y = np.asarray(raw_labels, dtype=np.float64).reshape(-1)
    n = int(len(y))
    max_pairs = n * (n - 1) // 2

    active = float(cfg.ORDINAL_MIN_DIFF if active_min_diff is None else active_min_diff)
    thr_set = sorted({round(float(t), 6) for t in thresholds} | {round(active, 6)})

    diff_mat = y[:, None] - y[None, :]
    counts: Dict[float, int] = {}
    for thr in thr_set:
        if thr <= 0.0:
            counts[thr] = int(np.sum(diff_mat > 0.0))
        else:
            counts[thr] = int(np.sum(diff_mat >= thr))

    return {
        "n_trials": n,
        "max_unordered_pairs": max_pairs,
        "active_min_diff": active,
        "active_valid_pairs": counts[round(active, 6)],
        "counts_by_threshold": counts,
    }


def print_ordinal_pair_table(
    pair_summary: Dict[str, Any],
    header: str = "",
) -> None:
    """Pretty-print valid pair combinations vs. difference threshold."""
    n = pair_summary["n_trials"]
    max_p = max(pair_summary["max_unordered_pairs"], 1)
    active = round(float(pair_summary["active_min_diff"]), 6)
    cap = cfg.ORDINAL_MAX_PAIRS_PER_EPOCH

    title = f"[DATA] Ordinal Pair Combinations | {header} | " if header else "[DATA] Ordinal Pair Combinations | "
    print(f"{title}N_train={n} (max unordered pairs={pair_summary['max_unordered_pairs']:,})")
    for thr, cnt in pair_summary["counts_by_threshold"].items():
        pct = 100.0 * cnt / max_p
        op = ">" if thr <= 0.0 else ">="
        marker = ""
        if thr == active:
            cap_note = (
                f", cap={cap:,}/ep"
                if (cfg.ORDINAL_PAIR_MODE.lower() == "explicit" and cap is not None)
                else ""
            )
            marker = f"  <-- ACTIVE (mode={cfg.ORDINAL_PAIR_MODE}, min_diff={cfg.ORDINAL_MIN_DIFF}{cap_note})"
        print(f"    diff {op:2s} {thr:4.2f} : {cnt:9,d} pairs ({pct:5.1f}%){marker}")


# =============================================================================
# 4. PyTorch Datasets & DataLoader Builder
# =============================================================================
class EEGTrialDataset(Dataset):
    """Single-trial dataset returning `(x, b, raw_label, binary_label)`."""

    def __init__(
        self,
        trials: np.ndarray,
        baselines: np.ndarray,
        raw_labels: np.ndarray,
        binary_labels: np.ndarray,
        channel_indices: Optional[Sequence[int]] = None,
        normalize_zscore: bool = False,
    ):
        if channel_indices is not None:
            ch = np.asarray(channel_indices, dtype=np.int64)
            trials = trials[:, ch, :]
            baselines = baselines[:, ch, :]
        if normalize_zscore:
            trials, baselines = normalize_trials_and_baselines(trials, baselines)
        self.trials = np.ascontiguousarray(trials, dtype=np.float32)
        self.baselines = np.ascontiguousarray(baselines, dtype=np.float32)
        self.raw_labels = np.asarray(raw_labels, dtype=np.float32)
        self.binary_labels = np.asarray(binary_labels, dtype=np.float32)

    def __len__(self) -> int:
        return int(len(self.raw_labels))

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.trials[idx]),
            torch.from_numpy(self.baselines[idx]),
            torch.tensor(self.raw_labels[idx], dtype=torch.float32),
            torch.tensor(self.binary_labels[idx], dtype=torch.float32),
        )


class ExplicitOrdinalPairDataset(Dataset):
    """
    Explicitly pairs all trials `(i, j)` in the training set with `y_i - y_j >= min_diff`,
    shuffles them each epoch, and optionally caps to `max_pairs_per_epoch`.
    """

    def __init__(
        self,
        trials: np.ndarray,
        baselines: np.ndarray,
        raw_labels: np.ndarray,
        channel_indices: Optional[Sequence[int]] = None,
        min_diff: float = 1.0,
        max_pairs_per_epoch: Optional[int] = 4096,
        normalize_zscore: bool = False,
        seed: Optional[int] = 42,
    ):
        if channel_indices is not None:
            ch = np.asarray(channel_indices, dtype=np.int64)
            trials = trials[:, ch, :]
            baselines = baselines[:, ch, :]
        if normalize_zscore:
            trials, baselines = normalize_trials_and_baselines(trials, baselines)
        self.trials = np.ascontiguousarray(trials, dtype=np.float32)
        self.baselines = np.ascontiguousarray(baselines, dtype=np.float32)
        self.raw_labels = np.asarray(raw_labels, dtype=np.float32)
        self.max_pairs_per_epoch = max_pairs_per_epoch

        diff = self.raw_labels[:, None] - self.raw_labels[None, :]
        ii, jj = np.where(diff > 0.0 if min_diff <= 0.0 else diff >= float(min_diff))
        if len(ii) == 0:
            raise ValueError(f"No valid training pairs found with score diff >= {min_diff}.")
        self.all_pairs = np.stack([ii, jj], axis=1).astype(np.int32)
        self.rng = np.random.default_rng(seed)
        self.active_pairs = self.all_pairs
        self.reshuffle()

    def reshuffle(self) -> None:
        n_total = len(self.all_pairs)
        if self.max_pairs_per_epoch is not None and self.max_pairs_per_epoch < n_total:
            pick = self.rng.choice(n_total, size=self.max_pairs_per_epoch, replace=False)
            self.active_pairs = self.all_pairs[pick]
        else:
            perm = self.rng.permutation(n_total)
            self.active_pairs = self.all_pairs[perm]

    def __len__(self) -> int:
        return int(len(self.active_pairs))

    def __getitem__(self, idx: int):
        i, j = int(self.active_pairs[idx, 0]), int(self.active_pairs[idx, 1])
        return (
            torch.from_numpy(self.trials[i]),
            torch.from_numpy(self.baselines[i]),
            torch.from_numpy(self.trials[j]),
            torch.from_numpy(self.baselines[j]),
        )


def build_split_dataloaders(
    tr_data: Dict[str, np.ndarray],
    va_data: Dict[str, np.ndarray],
    te_data: Dict[str, np.ndarray],
    channel_indices: Optional[Sequence[int]],
    device: torch.device,
    seed: Optional[int],
    already_normalized: bool = False,
) -> Dict[str, Any]:
    """
    Build all Stage 1 (ordinal) and Stage 2 (binary/eval) PyTorch DataLoaders for one run.
    If normalization is enabled, fit its statistics on training trials and reuse them
    for validation and test trials.
    """
    do_norm = False if already_normalized else bool(cfg.NORMALIZE_INPUT_ZSCORE)
    train_trials = tr_data["trials"]
    train_baselines = tr_data["baselines"]
    val_trials = va_data["trials"]
    val_baselines = va_data["baselines"]
    test_trials = te_data["trials"]
    test_baselines = te_data["baselines"]
    if do_norm:
        train_stats = (
            float(np.mean(train_trials, dtype=np.float64)),
            float(np.std(train_trials, dtype=np.float64)),
        )
        train_trials, train_baselines = normalize_trials_and_baselines(
            train_trials, train_baselines, stats=train_stats
        )
        val_trials, val_baselines = normalize_trials_and_baselines(
            val_trials, val_baselines, stats=train_stats
        )
        test_trials, test_baselines = normalize_trials_and_baselines(
            test_trials, test_baselines, stats=train_stats
        )

    pin = device.type == "cuda"
    pair_mode = cfg.ORDINAL_PAIR_MODE.lower()
    if pair_mode not in ("in_batch", "explicit"):
        raise ValueError(
            f"Unknown ORDINAL_PAIR_MODE '{cfg.ORDINAL_PAIR_MODE}'. Use 'in_batch' or 'explicit'."
        )

    train_trial_ds = EEGTrialDataset(
        train_trials,
        train_baselines,
        tr_data["raw_labels"],
        tr_data["binary_labels"],
        channel_indices=channel_indices,
        normalize_zscore=False,
    )
    val_ds = EEGTrialDataset(
        val_trials,
        val_baselines,
        va_data["raw_labels"],
        va_data["binary_labels"],
        channel_indices=channel_indices,
        normalize_zscore=False,
    )
    test_ds = EEGTrialDataset(
        test_trials,
        test_baselines,
        te_data["raw_labels"],
        te_data["binary_labels"],
        channel_indices=channel_indices,
        normalize_zscore=False,
    )

    if pair_mode == "in_batch":
        stage1_pair_ds = None
        stage1_train_loader = DataLoader(
            train_trial_ds,
            batch_size=cfg.TRAIN_BATCH_SIZE,
            shuffle=True,
            drop_last=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=pin,
        )
    else:
        stage1_pair_ds = ExplicitOrdinalPairDataset(
            train_trials,
            train_baselines,
            tr_data["raw_labels"],
            channel_indices=channel_indices,
            min_diff=cfg.ORDINAL_MIN_DIFF,
            max_pairs_per_epoch=cfg.ORDINAL_MAX_PAIRS_PER_EPOCH,
            normalize_zscore=False,
            seed=seed,
        )
        stage1_train_loader = DataLoader(
            stage1_pair_ds,
            batch_size=cfg.TRAIN_BATCH_SIZE,
            shuffle=False,  # stage1_pair_ds.reshuffle() handles epoch-level shuffling
            drop_last=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=pin,
        )

    stage2_train_loader = DataLoader(
        train_trial_ds,
        batch_size=cfg.TRAIN_BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=pin,
    )
    train_eval_loader = DataLoader(
        train_trial_ds,
        batch_size=cfg.EVAL_BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.EVAL_BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.EVAL_BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=pin,
    )

    return {
        "pair_mode": pair_mode,
        "stage1_pair_dataset": stage1_pair_ds,
        "stage1_train_loader": stage1_train_loader,
        "stage2_train_loader": stage2_train_loader,
        "train_eval_loader": train_eval_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }


# =============================================================================
# 5. Standalone Entry Point: Build Caches, Inspect Pair Thresholds & Verify Loaders
# =============================================================================
def run_data_preparation() -> None:
    t0 = time.perf_counter()
    targets = list(cfg.TARGET) if isinstance(cfg.TARGET, (list, tuple)) else [cfg.TARGET]
    label_modes = list(cfg.LABEL_MODE) if isinstance(cfg.LABEL_MODE, (list, tuple)) else [cfg.LABEL_MODE]
    seeds = list(cfg.SEED) if isinstance(cfg.SEED, (list, tuple)) else [cfg.SEED]
    input_modes = (
        list(cfg.TRAIN_INPUT_MODE)
        if isinstance(cfg.TRAIN_INPUT_MODE, (list, tuple))
        else [cfg.TRAIN_INPUT_MODE]
    )

    print(
        f"[DATA] Preparing DEAP caches | Filter={deap._filter_tag()} | "
        f"Inputs={input_modes} | ZNorm={cfg.NORMALIZE_INPUT_ZSCORE} | "
        f"Targets={targets} | Seeds={seeds}"
    )
    context = prepare_deap_context(targets)

    # Pre-warm waveform caches for all requested input modes
    waveform_store = None
    for inp_mode in input_modes:
        waveform_store = load_or_build_waveform_store(context, input_mode=inp_mode)

    assert waveform_store is not None
    all_subject_ids = context["all_subject_ids"]
    all_subjects = context["all_subjects"]

    # Print valid pair combinations against difference thresholds for every split & target
    for seed, label_mode, target in product(seeds, label_modes, targets):
        split_list = build_subject_splits(all_subjects, seed=seed, cv_folds=cfg.CV_FOLDS)
        all_raw_labels = context["labels_by_target"][target]
        for sp in split_list:
            tr_data = gather_split_arrays(
                waveform_store, all_raw_labels, all_subject_ids, sp["train"], label_mode
            )
            summary = summarize_ordinal_pair_thresholds(tr_data["raw_labels"])
            print_ordinal_pair_table(
                summary,
                header=f"Target='{target}' | Mode='{label_mode}' | Seed={seed} Fold={sp['fold']}",
            )

    del waveform_store
    gc.collect()
    print(f"\n[DATA] Preparation & pair-threshold check finished in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    run_data_preparation()
