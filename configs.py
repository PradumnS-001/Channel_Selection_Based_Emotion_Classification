"""
Global experiment configuration (dataset- and model-agnostic).
Modify values here only when switching datasets, models, splits, or hyperparameters.
"""

import os
from typing import Optional, Tuple, Union

# =============================================================================
# Experiment Switches & Reproducibility
# =============================================================================
DATASET: str = "deap"                  # e.g., "deap", "seed"
MODEL: str = "conv_transformer"        # e.g., "conv_transformer", "eegnet"
TARGET: str = "valence"                # e.g., "valence", "arousal"

# Set to an int (e.g., 42) for reproducible splits/sampling, or None for random runs
SEED: Optional[int] = 42

# Subject-wise (train, val, test) split:
#   - floats summing to 1.0 -> proportions (e.g., (0.70, 0.15, 0.15))
#   - ints summing to N_subjects -> exact subject counts (e.g., (22, 5, 5))
SPLIT: Tuple[Union[int, float], Union[int, float], Union[int, float]] = (22,5,5)

# =============================================================================
# Channel Selection Settings
# =============================================================================
CHANNEL_SELECTORS: Tuple[str, ...] = ("en", "end", "end_weighted", "fisher", "fisher_weighted")
TOP_K_CHANNELS: int = 12

# =============================================================================
# Label Normalization & Binarization (Blockable Steps)
# =============================================================================
# "zscore": per-subject z-score + optional DEAD_ZONE around 0.0
# "fixed_threshold": raw rating > FIXED_THRESHOLD (no per-subject z-score)
LABEL_MODE: str = "zscore"
DEAD_ZONE: Optional[Tuple[float, float]] = (-0.5, 0.5)   # set None to keep all trials
FIXED_THRESHOLD: float = 5.0

# =============================================================================
# Paths & Download Retry Settings (Modal-friendly via env overrides)
# =============================================================================
DATA_ROOT: str = os.getenv("DATA_ROOT", "./data")
OUTPUT_ROOT: str = os.getenv("OUTPUT_ROOT", "./outputs")

DOWNLOAD_MAX_RETRIES: int = 4
DOWNLOAD_RETRY_DELAY: float = 3.0      # seconds (scaled by attempt index)

# =============================================================================
# Frequency-Domain Spectral Whitening (Welch RMS + Hann + COLA)
# X_norm = X / (|B_bar| + eps), where eps = WHITEN_EPS_SCALE * mean_f(|B_bar|)
# =============================================================================
WHITEN_WIN_SEC: float = 0.5            # 0.5 s window -> 2 Hz frequency resolution
WHITEN_OVERLAP: float = 0.75           # 75% overlap -> quadratic Hann COLA
WHITEN_EPS_SCALE: float = 0.01         # 0.01 * mean across all frequency bins
WHITEN_MASK_STOPBAND: bool = True      # zero bins outside dataset's passband before ISTFT

ENTROPY_BINS: int = 64                 # bins for full-trial En / EnD / Fisher
WINDOW_ENTROPY_BINS: int = 32          # bins for short windows in weighted EnD
ENTROPY_CLIP_PERCENTILE: Optional[float] = None  # e.g., 1.0 to clip extreme spikes

END_WINDOW_SEC: float = 2.0            # sliding window size for baseline-subtracted EnD
END_SOFTMAX_TEMP: float = 1.0          # temperature for deviation weighting
END_CLIP_Z: float = 3.0                # cap |delta H| before softmax to resist artifacts