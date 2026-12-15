"""
Global experiment configuration (dataset- and model-agnostic).
Modify values here only when switching datasets, models, splits, or hyperparameters.
"""

import os
from typing import List, Optional, Tuple, Union

DATASET: str = "deap"
MODEL: str = "conv_transformer"

TARGET: Union[str, List[str], Tuple[str, ...]] = ["valence"]
LABEL_MODE: Union[str, List[str], Tuple[str, ...]] = ["fixed_threshold"]
SEED: Union[Optional[int], List[Optional[int]], Tuple[Optional[int], ...]] = [
    67,
    42,
    404,
    101,
]


SPLIT: Tuple[Union[int, float], Union[int, float], Union[int, float]] = (22, 5, 5)                                    # (0.7,0.2,0.1) OR (22, 5, 5)
CV_FOLDS: Optional[int] = None        # None or 8

CHANNEL_SELECTORS: Tuple[str, ...] = ("en", "end", "end_weighted")
TOP_K_CHANNELS: int = 12
USE_FEATURE_CACHE: bool = True
TRAIN_CHANNEL_MODES: Tuple[str, ...] = (
    "end_weighted",
    "all32",
    "en",
    "end",
    "gumbel",
    "random_1",
    "random_2",
)

DEAD_ZONE: Optional[Tuple[float, float]] = (-0.5, 0.5)
FIXED_THRESHOLD: float = 5.0
DATA_ROOT: str = os.getenv("DATA_ROOT", "./data")
OUTPUT_ROOT: str = os.getenv("OUTPUT_ROOT", "./outputs")
DOWNLOAD_MAX_RETRIES: int = 4
DOWNLOAD_RETRY_DELAY: float = 3.0

## Filter
USE_BANDPASS_FILTER: bool = False
BANDPASS_HZ: Tuple[float, float] = (4.0, 32.0)  # (low_hz, high_hz)
BANDPASS_ORDER: int = 8

WHITEN_WIN_SEC: float = 1.0
WHITEN_OVERLAP: float = 0.75
WHITEN_EPS_SCALE: float = 0.01
WHITEN_MASK_STOPBAND: bool = True

ENTROPY_BINS: int = 64
WINDOW_ENTROPY_BINS: int = 16
ENTROPY_CLIP_PERCENTILE: Optional[float] = 1.0  # Winsorization percentile; None disables clipping.

END_WINDOW_SEC: float = 1.0
END_STRIDE_SEC: float = 0.5
END_WEIGHT_TEMP: float = 0.5
END_WEIGHT_METHOD: str = "softmax"  # "tanh" or "softmax" over |delta_H| windows.
FISHER_USE_WITHIN_VAR: bool = True

# whitened / raw
TRAIN_INPUT_MODE: Union[str, List[str], Tuple[str, ...]]= "whitened" 
SUBTRACT_BASELINE: str = "none"  # "none", "gate", or "mean".
NORMALIZE_INPUT_ZSCORE: bool = True

MODEL_DIM: int = 16
MODEL_REGISTER_COUNT: int = 6
MODEL_USE_MOB_BLOCK: bool = True
MODEL_DROPOUT: float = 0.25

TRAIN_BATCH_SIZE: int = 32
EVAL_BATCH_SIZE: int = 64
NUM_WORKERS: int = 0
DEVICE: str = "cuda"  # "auto", "cuda", or "cpu".
USE_AMP: bool = True  # Use CUDA bfloat16 autocast when supported.

WEIGHT_DECAY: float = 1e-2
GRAD_CLIP_NORM: Optional[float] = 1.0
EMA_DECAY: float = 0.99

STAGE1_FLAT_EPOCHS: int = 10
STAGE1_DECAY_EPOCHS: int = 40
STAGE1_LR_START: float = 1e-3
STAGE1_LR_END: float = 1e-5

ORDINAL_MIN_DIFF: float = 2.5
ORDINAL_SCORE_REG: float = 1
# "in_batch": form valid pairs within each shuffled batch.
# "explicit": enumerate valid training pairs, shuffle, and cap at ORDINAL_MAX_PAIRS_PER_EPOCH.
ORDINAL_PAIR_MODE: str = "explicit"
ORDINAL_MAX_PAIRS_PER_EPOCH: Optional[int] = 4096

# Trained during Stage 1 and frozen during Stage 2.
GUMBEL_TAU_START: float = 2.0
GUMBEL_TAU_END: float = 0.1
GUMBEL_HARD: bool = True
GUMBEL_LR: float = 1e-2
GUMBEL_DUP_LAMBDA: float = 1.0

STAGE2_CLASSIFIER: str = "both"  # "lr", "svm", or "both".
STAGE2_EPOCHS: int = 10
STAGE2_HEAD_LR_START: float = 1e-3
STAGE2_HEAD_LR_END: float = 1e-4
STAGE2_BACKBONE_LR_START: float = 1e-5
STAGE2_BACKBONE_LR_END: float = 1e-6

# Used when STAGE2_CLASSIFIER is "svm" or "both".
SVM_KERNEL: str = "rbf"  # "rbf" or "linear".
SVM_C_GRID: Tuple[float, ...] = (0.1, 1.0, 10.0)

DEFAULT_USE_COMPILE: bool = True
DEFAULT_COMPILE_MODE: str = "default"
DEFAULT_COMPILE_BACKEND: str = "inductor"
