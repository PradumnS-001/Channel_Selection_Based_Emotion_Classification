"""
Global experiment configuration (dataset- and model-agnostic).
Modify values here only when switching datasets, models, splits, or hyperparameters.
"""

import os
from typing import List, Optional, Tuple, Union

# =============================================================================
# Experiment Switches & Reproducibility
# =============================================================================
DATASET: str = "deap"                  # e.g., "deap", "seed"
MODEL: str = "conv_transformer"        # e.g., "conv_transformer", "eegnet"
# TARGET, LABEL_MODE, and SEED accept one value or a list/tuple of values to sweep.
TARGET: Union[str, List[str], Tuple[str, ...]] = ["arousal", "valence"]

# Set to an int (e.g., 42) for reproducible splits/sampling, or None for random runs
SEED: Union[Optional[int], List[Optional[int]], Tuple[Optional[int], ...]] = [101, 67, 42, 404]

# Subject-wise (train, val, test) split:
#   - floats summing to 1.0 -> proportions (e.g., (0.70, 0.15, 0.15))
#   - ints summing to N_subjects -> exact subject counts (e.g., (22, 5, 5))
SPLIT: Tuple[Union[int, float], Union[int, float], Union[int, float]] = (22, 5, 5)

# =============================================================================
# Channel Selection Settings
# =============================================================================
CHANNEL_SELECTORS: Tuple[str, ...] = ("en", "end", "end_weighted")
TOP_K_CHANNELS: int = 12
USE_FEATURE_CACHE: bool = True         # cache per-trial entropy & tanh stats (~2.5 MB total)

# =============================================================================
# Label Normalization & Binarization (Blockable Steps)
# =============================================================================
# "zscore": per-subject z-score + optional DEAD_ZONE around 0.0
# "fixed_threshold": raw rating > FIXED_THRESHOLD (no per-subject z-score)
LABEL_MODE: Union[str, List[str], Tuple[str, ...]] = [ "fixed_threshold"]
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
# Optional Zero-Phase Butterworth Bandpass Filter (Applied Before Slicing)
# =============================================================================
USE_BANDPASS_FILTER: bool = True      # set True to apply zero-phase Butterworth bandpass
BANDPASS_HZ: Tuple[float, float] = (4.0, 32.0)  # (low_hz, high_hz) passband
BANDPASS_ORDER: int = 8                # 8th-order Butterworth SOS (zero-phase via sosfiltfilt)

# =============================================================================
# Frequency-Domain Spectral Whitening (Welch RMS + Hann + COLA)
# X_norm = X / (|B_bar| + eps), where eps = WHITEN_EPS_SCALE * mean_f(|B_bar|)
# =============================================================================
WHITEN_WIN_SEC: float = 1.0            # 1.0 s window -> 1 Hz frequency resolution
WHITEN_OVERLAP: float = 0.75           # 75% overlap -> quadratic Hann COLA
WHITEN_EPS_SCALE: float = 0.01         # 0.01 * mean across all frequency bins
WHITEN_MASK_STOPBAND: bool = True      # zero bins outside effective passband before ISTFT

# =============================================================================
# Entropy & Window-Weighted Baseline-Subtracted Parameters
# =============================================================================
ENTROPY_BINS: int = 64                 # bins for full-trial En / EnD / Fisher
WINDOW_ENTROPY_BINS: int = 16          # bins for 1 s windows (128 samples -> ~sqrt(128))
ENTROPY_CLIP_PERCENTILE: Optional[float] = 1.0  # 1st/99th percentile Winsorization

END_WINDOW_SEC: float = 1.0            # 1.0 s windows
END_STRIDE_SEC: float = 0.5            # calculate window weights every 0.5 s
END_WEIGHT_TEMP: float = 0.5           # scale tau for window-weight calculations
END_WEIGHT_METHOD: str = "softmax"        # "tanh" or "softmax" over |delta_H| windows
FISHER_USE_WITHIN_VAR: bool = True     # include within-trial weighted variance in WFisher