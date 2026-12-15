"""
DEAP EEG Emotion Classification Training Pipeline (Training, Checkpointing & Eval Only).
Data caching, pair-threshold reporting, normalization, and DataLoader construction live in `dataset.py`.

  - Stage 1: Ordinal pairwise pretraining (Bradley-Terry + 0.01 * s^2 regularizer)
             using `convTransEnc` (optionally fronted by `GumbelChannelSelector`).
             Schedule: AdamW (wd=1e-3), constant 1e-3 for 10 ep -> cosine to 1e-5 over 40 ep.
             Checkpoints best EMA pre-tuned model to `outputs/deap/checkpoints/<tag>/`.
  - Stage 2: Final binary classification head on top of the pretrained `mdim`-dim encoder:
               * `lr`  : fresh linear head (`1e-3 -> 1e-4`) + backbone fine-tune (`1e-5 -> 1e-6`)
                         on standard BCE over 10 epochs (Gumbel selector frozen if active).
               * `svm` : SVM fit on frozen Stage 1 embeddings (C tuned on validation).
               * `both`: runs both `lr` and `svm` from the exact same Stage 1 checkpoint.
             Checkpoints best after-tuned model(s) separately for downstream testing.
  - Precision & Compilation:
      * Native `torch.amp.autocast(..., dtype=torch.bfloat16)` when `cfg.USE_AMP=True`
        (no GradScaler needed for bf16).
      * Safe `torch.compile` (`dynamic=True`) when `USE_COMPILE=True` (reads `cfg.USE_COMPILE`
        if defined): compiles `encoder` only in Stage 1 (so annealing `GumbelChannelSelector.tau`
        never triggers recompiles), warms up RoPE `Transformer.M` before compiling, keeps
        uncompiled `raw_model` for optimizer / `ModelEMA` / checkpointing (no `_orig_mod.` keys),
        resets TorchDynamo between runs, and falls back cleanly to eager mode if Triton/compiler
        is unavailable.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import gc
import importlib.util
import json
import math
import platform
import time
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.optimize import minimize
from tqdm.auto import tqdm

import blocks
import configs as cfg
import dataset as ds
import deap
import functions as fn

try:
    from sklearn.svm import SVC
    _HAS_SKLEARN = True
except ImportError:
    SVC = None
    _HAS_SKLEARN = False

# =============================================================================
# 1. Device, Native BF16 Autocast Wrap, Safe torch.compile, Metrics & Schedules
# =============================================================================
def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"{device} ({torch.cuda.get_device_name(device)})"
    if device.type == "cpu":
        cpu_name = platform.processor() or platform.machine() or "CPU"
        return f"{device} ({cpu_name}, {torch.get_num_threads()} threads)"
    return str(device)


def is_bf16_enabled(device: torch.device) -> bool:
    if not cfg.USE_AMP:
        return False
    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            print("[TRAIN] Warning: CUDA GPU does not natively support bf16; running in fp32.")
            return False
        return True
    return device.type == "cpu"


def bf16_autocast(device: torch.device, enabled: bool):
    """Native bfloat16 autocast context manager (no GradScaler)."""
    if not enabled:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True)


def check_triton_available() -> Tuple[bool, str]:
    """Return `(is_available, version_or_reason)` for Triton."""
    if importlib.util.find_spec("triton") is None:
        return False, "not installed"
    try:
        import os
        os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"
        import triton
        ver = getattr(triton, "__version__", "installed")
        try:
            from torch._inductor.utils import has_triton
            if not has_triton():
                return False, f"triton {ver} found, but torch._inductor reports incompatible GPU/Triton"
        except Exception:
            pass
        return True, str(ver)
    except Exception as exc:
        return False, f"import failed ({exc})"

import os
import shutil
import subprocess

def _ensure_msvc_env() -> None:
    if platform.system() != "Windows" or shutil.which("cl") is not None:
        return
    vcvars = r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if not os.path.isfile(vcvars):
        return
    out = subprocess.check_output(
        f'cmd.exe /s /c "call "{vcvars}" >nul && set"',
        text=True,
    )
    for line in out.splitlines():
        if "=" in line and not line.startswith("="):
            k, v = line.split("=", 1)
            os.environ[k] = v

def is_compile_enabled(device: torch.device) -> Tuple[bool, str]:
    """Check whether `torch.compile` can run cleanly on `device`."""
    _ensure_msvc_env()
    want_compile = bool(getattr(cfg, "USE_COMPILE", cfg.DEFAULT_USE_COMPILE))
    if not want_compile:
        return False, "disabled in config"
    if not hasattr(torch, "compile"):
        return False, "torch.compile unavailable in this PyTorch version"

    backend = str(getattr(cfg, "COMPILE_BACKEND", cfg.DEFAULT_COMPILE_BACKEND))
    if device.type == "cuda" and backend == "inductor":
        ok, info = check_triton_available()
        if not ok:
            print(f"[TRAIN] Warning: torch.compile disabled (Triton {info}); falling back to eager mode.")
            return False, f"triton {info}"
        return True, f"{backend} (triton {info})"

    return True, backend


def _reset_dynamo() -> None:
    """Clear TorchDynamo compiled graph caches between sweep runs."""
    if hasattr(torch, "_dynamo"):
        try:
            torch._dynamo.reset()
        except Exception:
            pass


def _peek_sample_tensors(
    loader: DataLoader,
    device: torch.device,
    use_baseline: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Extract a 1-sample `(x, b)` pair from `loader.dataset` for RoPE/compile warmup."""
    sample = loader.dataset[0]
    x0 = sample[0].unsqueeze(0).to(device)
    b0 = sample[1].unsqueeze(0).to(device) if use_baseline else None
    return x0, b0


def _warmup_and_compile(
    raw_module: nn.Module,
    x_sample: torch.Tensor,
    b_sample: Optional[torch.Tensor],
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
    label: str = "model",
) -> Tuple[Callable[..., torch.Tensor], bool]:
    """
    1. Runs one eager warmup pass so `Transformer._apply_rope` populates `self.M`
       with the exact sequence length, device, and working dtype before tracing.
    2. Compiles `raw_module` with `dynamic=True` while leaving `raw_module` itself
       unwrapped for optimizer, `ModelEMA`, `copy.deepcopy`, and checkpointing.
    3. Verifies one compiled forward pass; falls back gracefully to eager on error.
    """
    was_training = raw_module.training
    raw_module.eval()
    with torch.no_grad(), bf16_autocast(device, use_bf16):
        _ = raw_module(x_sample, b_sample)

    if not use_compile:
        raw_module.train(was_training)
        return raw_module, False

    compile_mode = str(getattr(cfg, "COMPILE_MODE", cfg.DEFAULT_COMPILE_MODE))
    compile_backend = str(getattr(cfg, "COMPILE_BACKEND", cfg.DEFAULT_COMPILE_BACKEND))
    try:
        compile_kwargs: Dict[str, Any] = {"dynamic": True, "backend": compile_backend}
        if compile_backend == "inductor":
            compile_kwargs["mode"] = compile_mode
        compiled = torch.compile(raw_module, **compile_kwargs)
        with torch.no_grad(), bf16_autocast(device, use_bf16):
            _ = compiled(x_sample, b_sample)
        raw_module.train(was_training)
        return compiled, True
    except Exception as exc:
        print(f"[TRAIN] Warning: torch.compile failed on {label} ({type(exc).__name__}: {exc}); using eager mode.")
        _reset_dynamo()
        raw_module.train(was_training)
        return raw_module, False


def cosine_value(start: float, end: float, step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return float(end)
    frac = min(max(step / float(total_steps - 1), 0.0), 1.0)
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * frac)))


def stage1_lr_factor(epoch: int, flat_epochs: int, decay_epochs: int, lr_start: float, lr_end: float) -> float:
    """
    Returns exact multiplier in [lr_end / lr_start, 1.0]:
      - Constant 1.0 for epochs 0 .. flat_epochs - 1
      - Smooth cosine decay down to lr_end / lr_start over the next `decay_epochs` epochs.
    """
    if epoch < flat_epochs or decay_epochs <= 0:
        return 1.0
    step = min(epoch - flat_epochs + 1, decay_epochs)
    frac = step / float(decay_epochs)
    ratio = lr_end / max(lr_start, 1e-12)
    return float(ratio + 0.5 * (1.0 - ratio) * (1.0 + math.cos(math.pi * frac)))


def set_group_lrs(optimizer: torch.optim.Optimizer, lrs: Sequence[float]) -> None:
    for pg, lr in zip(optimizer.param_groups, lrs):
        pg["lr"] = float(lr)


def compute_binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.0) -> Dict[str, float]:
    """Compute Accuracy, Macro-F1, and exact AUROC from binary {0, 1} labels and continuous scores."""
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    preds = (scores >= threshold).astype(np.int64)

    acc = float(np.mean(preds == y_true))

    f1s = []
    for cls in (0, 1):
        tp = float(np.sum((preds == cls) & (y_true == cls)))
        fp = float(np.sum((preds == cls) & (y_true != cls)))
        fn_cnt = float(np.sum((preds != cls) & (y_true == cls)))
        denom = 2.0 * tp + fp + fn_cnt
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    macro_f1 = float(0.5 * (f1s[0] + f1s[1]))

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        auroc = float("nan")
    else:
        order = np.argsort(scores)
        sorted_scores = scores[order]
        ranks = np.empty(len(scores), dtype=np.float64)
        i = 0
        while i < len(sorted_scores):
            j = i + 1
            while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
            i = j
        sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
        auroc = (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)

    return {"acc": acc, "macro_f1": macro_f1, "auroc": float(auroc)}


def compute_all_pairs_ordinal_metrics(
    scores: torch.Tensor,
    raw_labels: torch.Tensor,
    min_diff: float = 1.0,
    score_reg: float = 0.01,
) -> Tuple[float, float, int]:
    """
    Compute exact all-pairs Bradley-Terry loss + score_reg * mean(s^2) and C-index
    over all ordered pairs (i, j) with y_i - y_j >= min_diff (or > 0 if min_diff <= 0).
    """
    s = scores.detach().to(torch.float64).reshape(-1)
    y = raw_labels.detach().to(torch.float64).reshape(-1)
    diff_y = y[:, None] - y[None, :]
    mask = (diff_y > 0.0) if min_diff <= 0.0 else (diff_y >= float(min_diff))
    n_pairs = int(mask.sum().item())
    reg = float(score_reg) * float(s.pow(2).mean().item())
    if n_pairs == 0:
        return reg, float("nan"), 0

    diff_s = (s[:, None] - s[None, :])[mask]
    pair_loss = float(F.softplus(-diff_s, threshold=20.0).mean().item())
    c_index = float((diff_s > 0.0).to(torch.float64).mean().item())
    return pair_loss + reg, c_index, n_pairs


# =============================================================================
# 2. Model Wrappers & Separate Checkpoint Save/Load Helpers
# =============================================================================
class OrdinalModel(nn.Module):
    """Wraps `convTransEnc(out_dim=1)` with an optional `GumbelChannelSelector`."""

    def __init__(self, encoder: blocks.convTransEnc, selector: Optional[blocks.GumbelChannelSelector] = None):
        super().__init__()
        self.selector = selector
        self.encoder = encoder

    def encode(self, x: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.selector is not None:
            if b is None:
                x = self.selector(x)
            else:
                x, b = self.selector(x, b)
        return self.encoder.encode(x, b)

    def forward(self, x: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.encoder.head(self.encode(x, b))


class _CompiledOrdinalRunner:
    """
    Forward-pass proxy for Stage 1:
      - Runs `raw_model.selector` eagerly (so annealing `selector.tau` never causes
        TorchDynamo recompilations).
      - Runs the compiled `encoder` (`convTransEnc`) sharing the exact same parameter
        tensors as `raw_model` (so `ModelEMA` shadow swaps and optimizer steps apply directly).
    """

    def __init__(self, raw_model: OrdinalModel, encoder_fn: Callable[..., torch.Tensor]):
        self.raw_model = raw_model
        self.encoder_fn = encoder_fn

    def __call__(self, x: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.raw_model.selector is not None:
            if b is None:
                x = self.raw_model.selector(x)
            else:
                x, b = self.raw_model.selector(x, b)
        return self.encoder_fn(x, b)


class Stage2BinaryModel(nn.Module):
    """
    Stage 2 Logistic Regression head (`nn.Linear(mdim, 1)`) built on top of the
    Stage 1 pretrained `convTransEnc` representation.
    If `frozen_channel_indices` is set (from Stage 1 Gumbel-Softmax), gathers those
    exact channels deterministically with zero trainable selector parameters.
    """

    def __init__(
        self,
        encoder: blocks.convTransEnc,
        frozen_channel_indices: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.head.parameters():
            p.requires_grad_(False)
        self.binary_head = nn.Linear(encoder.mdim, 1)
        if frozen_channel_indices is not None:
            self.register_buffer(
                "frozen_idx", torch.tensor(list(frozen_channel_indices), dtype=torch.long)
            )
        else:
            self.frozen_idx = None

    def _select(self, x: torch.Tensor, b: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.frozen_idx is None:
            return x, b
        x_sel = x.index_select(dim=-2, index=self.frozen_idx)
        b_sel = None if b is None else b.index_select(dim=-2, index=self.frozen_idx)
        return x_sel, b_sel

    def encode(self, x: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
        x, b = self._select(x, b)
        return self.encoder.encode(x, b)

    def forward(self, x: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.binary_head(self.encode(x, b))

    def backbone_parameters(self) -> List[nn.Parameter]:
        """All trainable encoder backbone params (excluding unused Stage 1 ordinal head)."""
        head_ids = {id(p) for p in self.encoder.head.parameters()}
        return [p for p in self.encoder.parameters() if p.requires_grad and id(p) not in head_ids]


def _cpu_state_dict(module: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def save_stage1_checkpoint(
    path: Path,
    ord_model: OrdinalModel,
    model_config: Dict[str, Any],
    selected_channel_indices: Sequence[int],
    selected_channel_names: Sequence[str],
    splits: Dict[str, List[int]],
    meta: Dict[str, Any],
    stage1_metrics: Dict[str, Any],
) -> Path:
    """Save pre-tuned (Stage 1 ordinal) EMA checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "stage1_pretuned",
        "model_state_dict": _cpu_state_dict(ord_model),
        "encoder_state_dict": _cpu_state_dict(ord_model.encoder),
        "selector_state_dict": _cpu_state_dict(ord_model.selector) if ord_model.selector is not None else None,
        "model_config": dict(model_config),
        "selected_channel_indices": list(selected_channel_indices),
        "selected_channel_names": list(selected_channel_names),
        "splits": splits,
        "meta": meta,
        "stage1_metrics": stage1_metrics,
    }
    torch.save(payload, path)
    return path


def save_stage2_lr_checkpoint(
    path: Path,
    s2_model: Stage2BinaryModel,
    model_config: Dict[str, Any],
    frozen_channel_indices: Optional[Sequence[int]],
    selected_channel_indices: Sequence[int],
    selected_channel_names: Sequence[str],
    splits: Dict[str, List[int]],
    meta: Dict[str, Any],
    stage2_metrics: Dict[str, Any],
) -> Path:
    """Save after-tuned (Stage 2 BCE logistic regression) EMA checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "stage2_aftertuned_lr",
        "model_state_dict": _cpu_state_dict(s2_model),
        "encoder_state_dict": _cpu_state_dict(s2_model.encoder),
        "binary_head_state_dict": _cpu_state_dict(s2_model.binary_head),
        "frozen_channel_indices": list(frozen_channel_indices) if frozen_channel_indices is not None else None,
        "model_config": dict(model_config),
        "selected_channel_indices": list(selected_channel_indices),
        "selected_channel_names": list(selected_channel_names),
        "splits": splits,
        "meta": meta,
        "stage2_metrics": stage2_metrics,
    }
    torch.save(payload, path)
    return path


def save_stage2_svm_checkpoint(
    path: Path,
    stage1_encoder: blocks.convTransEnc,
    svm_artifact: Dict[str, Any],
    model_config: Dict[str, Any],
    frozen_channel_indices: Optional[Sequence[int]],
    selected_channel_indices: Sequence[int],
    selected_channel_names: Sequence[str],
    splits: Dict[str, List[int]],
    meta: Dict[str, Any],
    stage2_metrics: Dict[str, Any],
) -> Path:
    """Save after-tuned (Stage 2 SVM on frozen Stage 1 embeddings) checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "stage2_aftertuned_svm",
        "encoder_state_dict": _cpu_state_dict(stage1_encoder),
        "frozen_channel_indices": list(frozen_channel_indices) if frozen_channel_indices is not None else None,
        "scaler_mean": svm_artifact["scaler_mean"],
        "scaler_std": svm_artifact["scaler_std"],
        "svm_model": svm_artifact["svm_model"],
        "svm_backend": svm_artifact["backend"],
        "model_config": dict(model_config),
        "selected_channel_indices": list(selected_channel_indices),
        "selected_channel_names": list(selected_channel_names),
        "splits": splits,
        "meta": meta,
        "stage2_metrics": stage2_metrics,
    }
    torch.save(payload, path)
    return path


def load_stage1_checkpoint(path: Path | str, device: torch.device | str = "cpu") -> Tuple[OrdinalModel, Dict[str, Any]]:
    """Reload a saved pre-tuned Stage 1 `OrdinalModel` + metadata for evaluation/experiments."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    mc = ckpt["model_config"]
    encoder = blocks.convTransEnc(**mc["encoder_kwargs"])
    selector = blocks.GumbelChannelSelector(**mc["selector_kwargs"]) if mc.get("selector_kwargs") else None
    model = OrdinalModel(encoder=encoder, selector=selector)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, ckpt


def load_stage2_lr_checkpoint(path: Path | str, device: torch.device | str = "cpu") -> Tuple[Stage2BinaryModel, Dict[str, Any]]:
    """Reload a saved after-tuned Stage 2 `Stage2BinaryModel` + metadata for evaluation/experiments."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    mc = ckpt["model_config"]
    encoder = blocks.convTransEnc(**mc["encoder_kwargs"])
    model = Stage2BinaryModel(encoder=encoder, frozen_channel_indices=ckpt["frozen_channel_indices"])
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, ckpt


# =============================================================================
# 3. Stage 1: Ordinal Pairwise Pretraining (Native BF16 Autocast + Safe Compile)
# =============================================================================
@torch.no_grad()
def _eval_ordinal_loader(
    raw_model: OrdinalModel,
    loader: DataLoader,
    device: torch.device,
    use_baseline: bool,
    use_bf16: bool,
    forward_fn: Optional[Callable[..., torch.Tensor]] = None,
) -> Tuple[float, float, int]:
    raw_model.eval()
    fn_eval = raw_model if forward_fn is None else forward_fn
    all_s, all_y = [], []
    for x, b, y_raw, _ in loader:
        x = x.to(device, non_blocking=True)
        b_in = b.to(device, non_blocking=True) if use_baseline else None
        with bf16_autocast(device, use_bf16):
            s = fn_eval(x, b_in).squeeze(-1)
        all_s.append(s.float().cpu())
        all_y.append(y_raw.cpu())
    scores = torch.cat(all_s, dim=0)
    labels = torch.cat(all_y, dim=0)
    return compute_all_pairs_ordinal_metrics(
        scores, labels, min_diff=cfg.ORDINAL_MIN_DIFF, score_reg=cfg.ORDINAL_SCORE_REG
    )


def run_stage1_ordinal_pretraining(
    model: OrdinalModel,
    loaders: Dict[str, Any],
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
) -> Tuple[Dict[str, Any], Callable[..., torch.Tensor]]:
    """
    Train `OrdinalModel` with Bradley-Terry pairwise loss + `ORDINAL_SCORE_REG * mean(s^2)`:
      - AdamW with `WEIGHT_DECAY` (1e-3), 0.0 on Gumbel selector logits.
      - Constant `STAGE1_LR_START` (1e-3) for `STAGE1_FLAT_EPOCHS` (10),
        then cosine decay to `STAGE1_LR_END` (1e-5) over `STAGE1_DECAY_EPOCHS` (40).
      - Compiles `model.encoder` only (leaving `GumbelChannelSelector` eager so `tau`
        annealing never recompiles) after an eager RoPE warmup pass.
      - Keeps uncompiled `model` for optimizer, `ModelEMA`, and checkpoints.
    """
    use_baseline = cfg.SUBTRACT_BASELINE != "none"
    total_epochs = int(cfg.STAGE1_FLAT_EPOCHS + cfg.STAGE1_DECAY_EPOCHS)
    tau_epochs = int(getattr(cfg, "GUMBEL_TAU_EPOCHS", total_epochs))
    pair_mode = loaders["pair_mode"]
    pair_ds = loaders["stage1_pair_dataset"]
    train_loader = loaders["stage1_train_loader"]
    val_loader = loaders["val_loader"]

    # Warmup RoPE & compile ONLY `model.encoder` (selector stays eager)
    x_samp, b_samp = _peek_sample_tensors(val_loader, device, use_baseline)
    if model.selector is not None:
        was_sel_train = model.selector.training
        model.selector.eval()
        with torch.no_grad():
            if b_samp is None:
                x_enc_samp = model.selector(x_samp)
                b_enc_samp = None
            else:
                x_enc_samp, b_enc_samp = model.selector(x_samp, b_samp)
        model.selector.train(was_sel_train)
    else:
        x_enc_samp, b_enc_samp = x_samp, b_samp

    compiled_encoder, compiled_ok = _warmup_and_compile(
        raw_module=model.encoder,
        x_sample=x_enc_samp,
        b_sample=b_enc_samp,
        device=device,
        use_bf16=use_bf16,
        use_compile=use_compile,
        label="Stage1 encoder",
    )
    fwd_runner: Callable[..., torch.Tensor] = (
        _CompiledOrdinalRunner(model, compiled_encoder) if compiled_ok else model
    )

    param_groups = []
    base_lrs = []
    if model.selector is not None:
        param_groups.append(
            {"params": list(model.selector.parameters()), "lr": cfg.GUMBEL_LR, "weight_decay": 0.0}
        )
        base_lrs.append(cfg.GUMBEL_LR)
    param_groups.append(
        {"params": list(model.encoder.parameters()), "lr": cfg.STAGE1_LR_START, "weight_decay": cfg.WEIGHT_DECAY}
    )
    base_lrs.append(cfg.STAGE1_LR_START)

    optimizer = torch.optim.AdamW(param_groups)
    ema = blocks.ModelEMA(model, decay=cfg.EMA_DECAY)

    best_val_loss = float("inf")
    best_val_cidx = float("nan")
    best_epoch = -1
    best_state = None
    fb_val_loss = float("inf")
    fb_val_cidx = float("nan")
    fb_epoch = -1
    fb_state = None

    epoch_progress = tqdm(range(total_epochs), desc="Stage 1", unit="epoch")
    progress_interval = max(1, len(train_loader) // 20)
    for epoch in epoch_progress:
        factor = stage1_lr_factor(
            epoch, cfg.STAGE1_FLAT_EPOCHS, cfg.STAGE1_DECAY_EPOCHS, cfg.STAGE1_LR_START, cfg.STAGE1_LR_END
        )
        set_group_lrs(optimizer, [lr0 * factor for lr0 in base_lrs])

        if model.selector is not None:
            model.selector.anneal_temperature(epoch, tau_epochs)
        if pair_ds is not None and epoch > 0:
            pair_ds.reshuffle()

        model.train()
        batch_progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{total_epochs}",
            unit="batch",
            leave=False,
        )
        for batch_idx, batch in enumerate(batch_progress, start=1):
            optimizer.zero_grad(set_to_none=True)
            if pair_mode == "in_batch":
                x, b, y_raw, _ = batch
                x = x.to(device, non_blocking=True)
                b_in = b.to(device, non_blocking=True) if use_baseline else None
                y_raw = y_raw.to(device, non_blocking=True)

                with bf16_autocast(device, use_bf16):
                    s = fwd_runner(x, b_in).squeeze(-1)

                s_f32 = s.float()
                diff_y = y_raw[:, None] - y_raw[None, :]
                mask = (diff_y > 0.0) if cfg.ORDINAL_MIN_DIFF <= 0.0 else (diff_y >= float(cfg.ORDINAL_MIN_DIFF))
                if not mask.any():
                    continue
                diff_s = (s_f32[:, None] - s_f32[None, :])[mask]
                loss = F.softplus(-diff_s, threshold=20.0).mean() + float(cfg.ORDINAL_SCORE_REG) * s_f32.pow(2).mean()
            else:
                xi, bi, xj, bj = batch
                xi = xi.to(device, non_blocking=True)
                xj = xj.to(device, non_blocking=True)
                bi_in = bi.to(device, non_blocking=True) if use_baseline else None
                bj_in = bj.to(device, non_blocking=True) if use_baseline else None

                with bf16_autocast(device, use_bf16):
                    si = fwd_runner(xi, bi_in).squeeze(-1)
                    sj = fwd_runner(xj, bj_in).squeeze(-1)

                si_f32, sj_f32 = si.float(), sj.float()
                loss = F.softplus(-(si_f32 - sj_f32), threshold=20.0).mean() + float(cfg.ORDINAL_SCORE_REG) * 0.5 * (
                    si_f32.pow(2).mean() + sj_f32.pow(2).mean()
                )

            if model.selector is not None and cfg.GUMBEL_DUP_LAMBDA > 0.0:
                loss = loss + float(cfg.GUMBEL_DUP_LAMBDA) * model.selector.duplicate_penalty()

            loss.backward()
            if cfg.GRAD_CLIP_NORM is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
            optimizer.step()
            ema.update(model)
            if batch_idx % progress_interval == 0 or batch_idx == len(train_loader):
                postfix = {"loss": f"{loss.detach().float().item():.4f}"}
                if model.selector is not None:
                    postfix["tau"] = f"{model.selector.tau:.3f}"
                batch_progress.set_postfix(postfix, refresh=False)

        ema.apply_shadow(model)
        val_loss, val_cidx, _ = _eval_ordinal_loader(
            model, val_loader, device, use_baseline, use_bf16, forward_fn=fwd_runner
        )
        dups = model.selector.duplicate_count() if model.selector is not None else 0
        epoch_progress.set_postfix(
            val_loss=f"{val_loss:.4f}",
            val_cidx=f"{val_cidx:.3f}",
            dups=dups,
            refresh=False,
        )

        if val_loss < fb_val_loss:
            fb_val_loss, fb_val_cidx, fb_epoch = val_loss, val_cidx, epoch
            fb_state = _cpu_state_dict(model)

        if dups == 0 and val_loss < best_val_loss:
            best_val_loss, best_val_cidx, best_epoch = val_loss, val_cidx, epoch
            best_state = _cpu_state_dict(model)

        ema.restore(model)

    if best_state is None:
        best_state = fb_state
        best_val_loss, best_val_cidx, best_epoch = fb_val_loss, fb_val_cidx, fb_epoch

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)

    gumbel_dups = model.selector.duplicate_count() if model.selector is not None else 0
    frozen_idx = (
        model.selector.get_selected_indices(unique=True).detach().cpu().tolist()
        if model.selector is not None
        else None
    )

    info = {
        "best_epoch": int(best_epoch),
        "val_ordinal_loss": float(best_val_loss),
        "val_c_index": float(best_val_cidx),
        "gumbel_raw_duplicates": int(gumbel_dups),
        "gumbel_selected_indices": frozen_idx,
        "compiled": bool(compiled_ok),
    }
    return info, fwd_runner


# =============================================================================
# 4. Stage 2A: Logistic Regression Head + Low-LR Backbone Fine-Tuning (BCE)
# =============================================================================
@torch.no_grad()
def _eval_binary_model(
    raw_model: Stage2BinaryModel,
    loader: DataLoader,
    device: torch.device,
    use_baseline: bool,
    use_bf16: bool,
    forward_fn: Optional[Callable[..., torch.Tensor]] = None,
) -> Dict[str, float]:
    raw_model.eval()
    fn_eval = raw_model if forward_fn is None else forward_fn
    all_logits, all_y = [], []
    for x, b, _, y_bin in loader:
        x = x.to(device, non_blocking=True)
        b_in = b.to(device, non_blocking=True) if use_baseline else None
        with bf16_autocast(device, use_bf16):
            logits = fn_eval(x, b_in).squeeze(-1)
        all_logits.append(logits.float().cpu())
        all_y.append(y_bin.cpu())
    logits_cat = torch.cat(all_logits, dim=0)
    y_cat = torch.cat(all_y, dim=0)
    bce = float(F.binary_cross_entropy_with_logits(logits_cat, y_cat).item())
    metrics = compute_binary_metrics(y_cat.numpy(), logits_cat.numpy(), threshold=0.0)
    metrics["bce"] = bce
    return metrics


def run_stage2_logistic_regression(
    stage1_encoder: blocks.convTransEnc,
    frozen_channel_indices: Optional[Sequence[int]],
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
) -> Tuple[Dict[str, float], Stage2BinaryModel]:
    """
    Stage 2 PyTorch Logistic Regression head on top of pretrained encoder:
      - Head `(w, b)` LR: `STAGE2_HEAD_LR_START` (1e-3) -> `STAGE2_HEAD_LR_END` (1e-4) cosine.
      - Backbone LR: `STAGE2_BACKBONE_LR_START` (1e-5) -> `STAGE2_BACKBONE_LR_END` (1e-6) cosine.
      - Gumbel selector is frozen; native bf16 autocast + safe `torch.compile` on forward pass,
        with uncompiled `model` kept for optimizer, `ModelEMA`, and checkpointing.
    """
    use_baseline = cfg.SUBTRACT_BASELINE != "none"
    encoder_copy = copy.deepcopy(stage1_encoder).to(device)
    model = Stage2BinaryModel(encoder_copy, frozen_channel_indices=frozen_channel_indices).to(device)

    x_samp, b_samp = _peek_sample_tensors(val_loader, device, use_baseline)
    fwd_runner, _ = _warmup_and_compile(
        raw_module=model,
        x_sample=x_samp,
        b_sample=b_samp,
        device=device,
        use_bf16=use_bf16,
        use_compile=use_compile,
        label="Stage2 LR model",
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.binary_head.parameters()), "lr": cfg.STAGE2_HEAD_LR_START, "weight_decay": cfg.WEIGHT_DECAY},
            {"params": model.backbone_parameters(), "lr": cfg.STAGE2_BACKBONE_LR_START, "weight_decay": cfg.WEIGHT_DECAY},
        ]
    )
    criterion = nn.BCEWithLogitsLoss()
    ema = blocks.ModelEMA(model, decay=cfg.EMA_DECAY)

    best_key = (-1.0, -float("inf"))
    best_val_metrics: Dict[str, float] = {}
    best_epoch = -1
    best_state = None

    epoch_progress = tqdm(range(cfg.STAGE2_EPOCHS), desc="Stage 2", unit="epoch")
    progress_interval = max(1, len(train_loader) // 10)
    for epoch in epoch_progress:
        head_lr = cosine_value(cfg.STAGE2_HEAD_LR_START, cfg.STAGE2_HEAD_LR_END, epoch, cfg.STAGE2_EPOCHS)
        bb_lr = cosine_value(cfg.STAGE2_BACKBONE_LR_START, cfg.STAGE2_BACKBONE_LR_END, epoch, cfg.STAGE2_EPOCHS)
        set_group_lrs(optimizer, [head_lr, bb_lr])

        model.train()
        batch_progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{cfg.STAGE2_EPOCHS}",
            unit="batch",
            leave=False,
        )
        for batch_idx, (x, b, _, y_bin) in enumerate(batch_progress, start=1):
            x = x.to(device, non_blocking=True)
            b_in = b.to(device, non_blocking=True) if use_baseline else None
            y_bin = y_bin.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with bf16_autocast(device, use_bf16):
                logits = fwd_runner(x, b_in).squeeze(-1)

            loss = criterion(logits.float(), y_bin)
            loss.backward()
            if cfg.GRAD_CLIP_NORM is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
            optimizer.step()
            ema.update(model)
            if batch_idx % progress_interval == 0 or batch_idx == len(train_loader):
                batch_progress.set_postfix(
                    loss=f"{loss.detach().float().item():.4f}",
                    refresh=False,
                )

        ema.apply_shadow(model)
        val_m = _eval_binary_model(model, val_loader, device, use_baseline, use_bf16, forward_fn=fwd_runner)
        epoch_progress.set_postfix(
            val_f1=f"{val_m['macro_f1']:.3f}",
            val_bce=f"{val_m['bce']:.4f}",
            refresh=False,
        )
        key = (val_m["macro_f1"], -val_m["bce"])
        if key > best_key:
            best_key = key
            best_val_metrics = val_m
            best_epoch = epoch
            best_state = _cpu_state_dict(model)
        ema.restore(model)

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    test_m = _eval_binary_model(model, test_loader, device, use_baseline, use_bf16, forward_fn=fwd_runner)

    metrics = {
        "best_epoch": int(best_epoch),
        "val_acc": best_val_metrics["acc"],
        "val_macro_f1": best_val_metrics["macro_f1"],
        "val_auroc": best_val_metrics["auroc"],
        "val_bce": best_val_metrics["bce"],
        "test_acc": test_m["acc"],
        "test_macro_f1": test_m["macro_f1"],
        "test_auroc": test_m["auroc"],
        "test_bce": test_m["bce"],
    }
    return metrics, model


# =============================================================================
# 5. Stage 2B: Frozen Stage 1 Embeddings + SVM (sklearn / pure SciPy fallback)
# =============================================================================
@torch.no_grad()
def _extract_embeddings(
    encoder: blocks.convTransEnc,
    frozen_channel_indices: Optional[Sequence[int]],
    loader: DataLoader,
    device: torch.device,
    use_baseline: bool,
    use_bf16: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    wrapper = Stage2BinaryModel(copy.deepcopy(encoder), frozen_channel_indices=frozen_channel_indices).to(device)
    wrapper.eval()
    feats, labels = [], []
    for x, b, _, y_bin in loader:
        x = x.to(device, non_blocking=True)
        b_in = b.to(device, non_blocking=True) if use_baseline else None
        with bf16_autocast(device, use_bf16):
            h = wrapper.encode(x, b_in)
        feats.append(h.float().cpu().numpy())
        labels.append(y_bin.numpy())
    return np.concatenate(feats, axis=0).astype(np.float64), np.concatenate(labels, axis=0).astype(np.int64)


def _fit_scipy_linear_svm(X: np.ndarray, y: np.ndarray, C: float) -> Tuple[np.ndarray, float]:
    """Pure SciPy L2-regularized squared-hinge linear SVM fallback (used if sklearn is absent)."""
    y_pm = np.where(y > 0, 1.0, -1.0)
    d = X.shape[1]

    def obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        margins = 1.0 - y_pm * (X @ w + b)
        active = margins > 0.0
        loss = 0.5 * float(np.dot(w, w)) + C * float(np.sum(margins[active] ** 2))
        grad_w = w.copy()
        grad_b = 0.0
        if np.any(active):
            coeff = -2.0 * C * margins[active] * y_pm[active]
            grad_w += X[active].T @ coeff
            grad_b = float(np.sum(coeff))
        return loss, np.append(grad_w, grad_b)

    res = minimize(obj_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d])


def run_stage2_svm(
    stage1_encoder: blocks.convTransEnc,
    frozen_channel_indices: Optional[Sequence[int]],
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Fit an SVM on frozen Stage 1 `mdim`-dim embeddings (standardized strictly on train split),
    tune `C` over `cfg.SVM_C_GRID` on Val Macro-F1, and evaluate once on Test.
    """
    use_baseline = cfg.SUBTRACT_BASELINE != "none"
    X_tr, y_tr = _extract_embeddings(stage1_encoder, frozen_channel_indices, train_loader, device, use_baseline, use_bf16)
    X_va, y_va = _extract_embeddings(stage1_encoder, frozen_channel_indices, val_loader, device, use_baseline, use_bf16)
    X_te, y_te = _extract_embeddings(stage1_encoder, frozen_channel_indices, test_loader, device, use_baseline, use_bf16)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    X_tr_s = (X_tr - mu) / sd
    X_va_s = (X_va - mu) / sd
    X_te_s = (X_te - mu) / sd

    best_key = (-1.0, -1.0)
    best_c = cfg.SVM_C_GRID[0]
    best_val_m: Dict[str, float] = {}
    best_te_scores: Optional[np.ndarray] = None
    best_svm_model: Any = None
    backend = "sklearn_svc" if _HAS_SKLEARN else "scipy_l2_svm"

    for c_val in cfg.SVM_C_GRID:
        if _HAS_SKLEARN:
            clf = SVC(C=float(c_val), kernel=cfg.SVM_KERNEL)
            clf.fit(X_tr_s, y_tr)
            va_scores = clf.decision_function(X_va_s)
            te_scores = clf.decision_function(X_te_s)
            model_obj: Any = clf
        else:
            w, b = _fit_scipy_linear_svm(X_tr_s, y_tr, C=float(c_val))
            va_scores = X_va_s @ w + b
            te_scores = X_te_s @ w + b
            model_obj = {"w": w, "b": b}

        val_m = compute_binary_metrics(y_va, va_scores, threshold=0.0)
        key = (val_m["macro_f1"], val_m["acc"])
        if key > best_key:
            best_key = key
            best_c = float(c_val)
            best_val_m = val_m
            best_te_scores = te_scores
            best_svm_model = model_obj

    assert best_te_scores is not None
    test_m = compute_binary_metrics(y_te, best_te_scores, threshold=0.0)

    metrics = {
        "backend": backend,
        "best_C": float(best_c),
        "val_acc": best_val_m["acc"],
        "val_macro_f1": best_val_m["macro_f1"],
        "val_auroc": best_val_m["auroc"],
        "test_acc": test_m["acc"],
        "test_macro_f1": test_m["macro_f1"],
        "test_auroc": test_m["auroc"],
    }
    artifact = {
        "backend": backend,
        "scaler_mean": mu,
        "scaler_std": sd,
        "svm_model": best_svm_model,
    }
    return metrics, artifact


# =============================================================================
# 6. Summary Writers & Main Training Loop
# =============================================================================
def _run_tag(input_modes: Sequence[str], targets: Sequence[str]) -> str:
    cv_tag = f"cv{cfg.CV_FOLDS}" if cfg.CV_FOLDS is not None else f"split{'-'.join(map(str, cfg.SPLIT))}"
    inp_tag = "-".join(input_modes)
    tgt_tag = "-".join(targets)
    return f"{deap._output_filter_tag()}_{inp_tag}_sb{cfg.SUBTRACT_BASELINE}_{cfg.STAGE2_CLASSIFIER}_{cv_tag}_{tgt_tag}"


def _write_summary_outputs(
    records: List[Dict[str, Any]],
    output_root: str,
    tag: str,
    use_compile: bool,
) -> Tuple[Path, Path, Path]:
    out_dir = Path(output_root) / "deap"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"train_results_{tag}.json"
    csv_path = out_dir / f"train_summary_{tag}.csv"
    txt_path = out_dir / f"train_summary_{tag}.txt"

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(records, jf, indent=2)

    flat_rows = []
    for rec in records:
        for clf_name, res in rec["stage2"].items():
            flat_rows.append(
                {
                    "input_mode": rec["input_mode"],
                    "target": rec["target"],
                    "label_mode": rec["label_mode"],
                    "seed": rec["seed"],
                    "fold": rec["fold"],
                    "channel_mode": rec["channel_mode"],
                    "classifier": clf_name,
                    "stage1_val_c_index": rec["stage1"]["val_c_index"],
                    "stage1_test_c_index": rec["stage1"]["test_c_index"],
                    "val_acc": res["val_acc"],
                    "val_macro_f1": res["val_macro_f1"],
                    "val_auroc": res["val_auroc"],
                    "test_acc": res["test_acc"],
                    "test_macro_f1": res["test_macro_f1"],
                    "test_auroc": res["test_auroc"],
                    "channels": " ".join(rec["selected_channel_names"]),
                }
            )

    if flat_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)

    groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in flat_rows:
        groups[(row["input_mode"], row["target"], row["classifier"], row["channel_mode"])].append(row)

    lines = [
        f"DEAP Training Summary | Filter: {deap._filter_tag()} | Subtract Baseline: {cfg.SUBTRACT_BASELINE}",
        f"Stage 1: Ordinal ({cfg.ORDINAL_PAIR_MODE}, min_diff={cfg.ORDINAL_MIN_DIFF}, reg={cfg.ORDINAL_SCORE_REG}) "
        f"| Stage 2: {cfg.STAGE2_CLASSIFIER} | BF16: {cfg.USE_AMP} | Compile: {use_compile}",
        "=" * 96,
        f"{'Input':<9} {'Target':<8} {'Clf':<4} {'ChannelMode':<14} {'N':>2} | "
        f"{'Test Acc':<15} {'Test Macro-F1':<15} {'Test AUROC':<15} {'S1 C-Idx':<13}",
        "-" * 96,
    ]
    for (inp, tgt, clf_name, ch_mode), rows in groups.items():
        accs = np.array([r["test_acc"] for r in rows], dtype=np.float64) * 100.0
        f1s = np.array([r["test_macro_f1"] for r in rows], dtype=np.float64) * 100.0
        aucs = np.array([r["test_auroc"] for r in rows], dtype=np.float64) * 100.0
        cidxs = np.array([r["stage1_test_c_index"] for r in rows], dtype=np.float64) * 100.0
        lines.append(
            f"{inp:<9} {tgt:<8} {clf_name:<4} {ch_mode:<14} {len(rows):>2} | "
            f"{accs.mean():5.2f} +/- {accs.std():4.2f} | "
            f"{f1s.mean():5.2f} +/- {f1s.std():4.2f} | "
            f"{np.nanmean(aucs):5.2f} +/- {np.nanstd(aucs):4.2f} | "
            f"{np.nanmean(cidxs):5.2f} +/- {np.nanstd(cidxs):4.2f}"
        )

    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, txt_path


def run_training_pipeline() -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    device = resolve_device(cfg.DEVICE)
    use_bf16 = is_bf16_enabled(device)
    use_compile, compile_desc = is_compile_enabled(device)

    targets = list(cfg.TARGET) if isinstance(cfg.TARGET, (list, tuple)) else [cfg.TARGET]
    label_modes = list(cfg.LABEL_MODE) if isinstance(cfg.LABEL_MODE, (list, tuple)) else [cfg.LABEL_MODE]
    seeds = list(cfg.SEED) if isinstance(cfg.SEED, (list, tuple)) else [cfg.SEED]
    input_modes = (
        list(cfg.TRAIN_INPUT_MODE)
        if isinstance(cfg.TRAIN_INPUT_MODE, (list, tuple))
        else [cfg.TRAIN_INPUT_MODE]
    )
    channel_modes = list(cfg.TRAIN_CHANNEL_MODES)

    stage2_mode = cfg.STAGE2_CLASSIFIER.lower()
    if stage2_mode not in ("lr", "svm", "both"):
        raise ValueError(f"Unknown STAGE2_CLASSIFIER '{cfg.STAGE2_CLASSIFIER}'. Use 'lr', 'svm', or 'both'.")

    tag = _run_tag(input_modes, targets)
    ckpt_root = Path(cfg.OUTPUT_ROOT) / "deap" / "checkpoints" / tag
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # Delegate all DEAP discovery, caching, and feature loading to dataset.py
    context = ds.prepare_deap_context(targets)
    all_subjects = context["all_subjects"]
    all_subject_ids = context["all_subject_ids"]
    use_baseline = cfg.SUBTRACT_BASELINE != "none"

    print(
        f"[TRAIN] Device={describe_device(device)} | BF16={use_bf16} | "
        f"Compile={use_compile} ({compile_desc}) | Labels={context['label_source']} | "
        f"Filter={deap._filter_tag()} | Inputs={input_modes} | SubtractBaseline={cfg.SUBTRACT_BASELINE} | "
        f"Stage2={stage2_mode}\n[TRAIN] Checkpoints -> {ckpt_root}"
    )

    records: List[Dict[str, Any]] = []

    for inp_mode in input_modes:
        waveform_store = ds.load_or_build_waveform_store(context, input_mode=inp_mode)
        feats_all = context["white_feats"] if inp_mode.lower() == "whitened" else context["raw_feats"]

        for seed, label_mode, target in product(seeds, label_modes, targets):
            split_list = ds.build_subject_splits(all_subjects, seed=seed, cv_folds=cfg.CV_FOLDS)
            all_raw_labels = context["labels_by_target"][target]

            for sp in split_list:
                fold_idx = sp["fold"]
                tr_data = ds.gather_split_arrays(waveform_store, all_raw_labels, all_subject_ids, sp["train"], label_mode)
                va_data = ds.gather_split_arrays(waveform_store, all_raw_labels, all_subject_ids, sp["val"], label_mode)
                te_data = ds.gather_split_arrays(waveform_store, all_raw_labels, all_subject_ids, sp["test"], label_mode)

                # Print valid ordinal pair counts vs. score-difference thresholds for this split
                pair_summary = ds.summarize_ordinal_pair_thresholds(tr_data["raw_labels"])
                ds.print_ordinal_pair_table(
                    pair_summary,
                    header=f"Input='{inp_mode}' | Target='{target}' | Seed={seed} Fold={fold_idx}",
                )

                for ch_mode in channel_modes:
                    run_t0 = time.perf_counter()
                    run_seed = (0 if seed is None else int(seed)) + fold_idx * 100
                    fn.set_seed(run_seed)

                    try:
                        ch_idx = ds.resolve_channel_mode(
                            mode=ch_mode,
                            train_sids=sp["train"],
                            feats_all=feats_all,
                            all_raw_labels=all_raw_labels,
                            label_mode=label_mode,
                            seed=seed,
                            fold_idx=fold_idx,
                        )

                        is_gumbel = ch_mode.lower() == "gumbel"
                        if is_gumbel:
                            selector_kwargs: Optional[Dict[str, Any]] = dict(
                                in_channels=deap.N_EEG_CHANNELS,
                                out_channels=cfg.TOP_K_CHANNELS,
                                tau_start=cfg.GUMBEL_TAU_START,
                                tau_end=cfg.GUMBEL_TAU_END,
                                hard=cfg.GUMBEL_HARD,
                            )
                            selector = blocks.GumbelChannelSelector(**selector_kwargs)
                            enc_in_dim = cfg.TOP_K_CHANNELS
                        else:
                            assert ch_idx is not None
                            selector_kwargs = None
                            selector = None
                            enc_in_dim = len(ch_idx)

                        encoder_kwargs: Dict[str, Any] = dict(
                            in_dim=enc_in_dim,
                            out_dim=1,
                            mdim=cfg.MODEL_DIM,
                            register_count=cfg.MODEL_REGISTER_COUNT,
                            use_mob_block=cfg.MODEL_USE_MOB_BLOCK,
                            subtract_baseline=cfg.SUBTRACT_BASELINE,
                            p_drop=cfg.MODEL_DROPOUT,
                        )
                        model_config = {
                            "encoder_kwargs": encoder_kwargs,
                            "selector_kwargs": selector_kwargs,
                        }

                        encoder = blocks.convTransEnc(**encoder_kwargs)
                        ord_model = OrdinalModel(encoder=encoder, selector=selector).to(device)
                        total_params = sum(param.numel() for param in ord_model.parameters())
                        trainable_params = sum(
                            param.numel() for param in ord_model.parameters() if param.requires_grad
                        )
                        print(
                            f"\n[TRAIN] Starting {inp_mode.upper()} | {target} | "
                            f"seed={seed} fold={fold_idx} | channel selection={ch_mode.upper()} "
                            f"({enc_in_dim} input channels) | model mdim={cfg.MODEL_DIM} "
                            f"dropout={cfg.MODEL_DROPOUT} | parameters={total_params:,} "
                            f"(trainable={trainable_params:,})"
                        )

                        # Build DataLoaders; normalization statistics are fit on this fold's training set.
                        loaders = ds.build_split_dataloaders(
                            tr_data=tr_data,
                            va_data=va_data,
                            te_data=te_data,
                            channel_indices=ch_idx,
                            device=device,
                            seed=run_seed,
                            already_normalized=False,
                        )

                        # --- Stage 1: Ordinal Pretraining ---
                        s1_info, s1_runner = run_stage1_ordinal_pretraining(
                            model=ord_model,
                            loaders=loaders,
                            device=device,
                            use_bf16=use_bf16,
                            use_compile=use_compile,
                        )
                        te_ord_loss, te_cidx, _ = _eval_ordinal_loader(
                            ord_model, loaders["test_loader"], device, use_baseline, use_bf16, forward_fn=s1_runner
                        )
                        s1_info["test_ordinal_loss"] = float(te_ord_loss)
                        s1_info["test_c_index"] = float(te_cidx)

                        frozen_gumbel_idx = s1_info["gumbel_selected_indices"] if is_gumbel else None
                        final_ch_idx = frozen_gumbel_idx if is_gumbel else ch_idx
                        assert final_ch_idx is not None
                        final_ch_names = [deap.DEAP_CHANNELS[i] for i in final_ch_idx]

                        run_id = f"{inp_mode}_{target}_{label_mode}_s{seed}_f{fold_idx}_{ch_mode}"
                        splits_dict = {"train": sp["train"], "val": sp["val"], "test": sp["test"]}
                        run_meta = {
                            "input_mode": inp_mode,
                            "target": target,
                            "label_mode": label_mode,
                            "seed": seed,
                            "fold": fold_idx,
                            "channel_mode": ch_mode,
                            "filter_tag": deap._filter_tag(),
                            "subtract_baseline": cfg.SUBTRACT_BASELINE,
                            "normalize_zscore": cfg.NORMALIZE_INPUT_ZSCORE,
                            "ordinal_min_diff": cfg.ORDINAL_MIN_DIFF,
                            "use_bf16": use_bf16,
                            "use_compile": use_compile,
                        }

                        # Checkpoint 1: Pre-tuned (Stage 1 ordinal) model
                        s1_ckpt_path = save_stage1_checkpoint(
                            path=ckpt_root / f"{run_id}_pretuned_stage1.pt",
                            ord_model=ord_model,
                            model_config=model_config,
                            selected_channel_indices=final_ch_idx,
                            selected_channel_names=final_ch_names,
                            splits=splits_dict,
                            meta=run_meta,
                            stage1_metrics=s1_info,
                        )
                        ckpt_paths: Dict[str, str] = {"stage1_pretuned": str(s1_ckpt_path)}

                        # --- Stage 2: After-Tuned Binary Classifier (LR, SVM, or Both) ---
                        s2_results: Dict[str, Dict[str, Any]] = {}
                        if stage2_mode in ("svm", "both"):
                            svm_metrics, svm_artifact = run_stage2_svm(
                                stage1_encoder=ord_model.encoder,
                                frozen_channel_indices=frozen_gumbel_idx,
                                train_loader=loaders["train_eval_loader"],
                                val_loader=loaders["val_loader"],
                                test_loader=loaders["test_loader"],
                                device=device,
                                use_bf16=use_bf16,
                            )
                            s2_results["svm"] = svm_metrics
                            svm_ckpt_path = save_stage2_svm_checkpoint(
                                path=ckpt_root / f"{run_id}_aftertuned_stage2_svm.pt",
                                stage1_encoder=ord_model.encoder,
                                svm_artifact=svm_artifact,
                                model_config=model_config,
                                frozen_channel_indices=frozen_gumbel_idx,
                                selected_channel_indices=final_ch_idx,
                                selected_channel_names=final_ch_names,
                                splits=splits_dict,
                                meta=run_meta,
                                stage2_metrics=svm_metrics,
                            )
                            ckpt_paths["stage2_aftertuned_svm"] = str(svm_ckpt_path)

                        if stage2_mode in ("lr", "both"):
                            lr_metrics, s2_model = run_stage2_logistic_regression(
                                stage1_encoder=ord_model.encoder,
                                frozen_channel_indices=frozen_gumbel_idx,
                                train_loader=loaders["stage2_train_loader"],
                                val_loader=loaders["val_loader"],
                                test_loader=loaders["test_loader"],
                                device=device,
                                use_bf16=use_bf16,
                                use_compile=use_compile,
                            )
                            s2_results["lr"] = lr_metrics
                            lr_ckpt_path = save_stage2_lr_checkpoint(
                                path=ckpt_root / f"{run_id}_aftertuned_stage2_lr.pt",
                                s2_model=s2_model,
                                model_config=model_config,
                                frozen_channel_indices=frozen_gumbel_idx,
                                selected_channel_indices=final_ch_idx,
                                selected_channel_names=final_ch_names,
                                splits=splits_dict,
                                meta=run_meta,
                                stage2_metrics=lr_metrics,
                            )
                            ckpt_paths["stage2_aftertuned_lr"] = str(lr_ckpt_path)

                        dt = time.perf_counter() - run_t0
                        clf_summary = " | ".join(
                            f"{k.upper()} Test Acc={v['test_acc']*100:.2f}% F1={v['test_macro_f1']*100:.2f}% AUC={v['test_auroc']*100:.2f}%"
                            for k, v in s2_results.items()
                        )
                        print(
                            f"[{inp_mode.upper():<8} | {target:<7} | seed={seed} f={fold_idx} | {ch_mode:<12}] "
                            f"S1 C-idx={s1_info['test_c_index']*100:.2f}% | {clf_summary} ({dt:.1f}s)"
                        )

                        records.append(
                            {
                                "input_mode": inp_mode,
                                "target": target,
                                "label_mode": label_mode,
                                "seed": seed,
                                "fold": fold_idx,
                                "splits": splits_dict,
                                "channel_mode": ch_mode,
                                "selected_channel_indices": list(final_ch_idx),
                                "selected_channel_names": final_ch_names,
                                "pair_summary": {
                                    "n_train_trials": pair_summary["n_trials"],
                                    "active_min_diff": pair_summary["active_min_diff"],
                                    "active_valid_pairs": pair_summary["active_valid_pairs"],
                                },
                                "stage1": s1_info,
                                "stage2": s2_results,
                                "checkpoints": ckpt_paths,
                                "elapsed_sec": round(dt, 2),
                            }
                        )
                    finally:
                        # Prevent compiled graph accumulation across different in_dim / sweep runs
                        if use_compile:
                            _reset_dynamo()

        del waveform_store
        gc.collect()

    json_path, csv_path, txt_path = _write_summary_outputs(records, cfg.OUTPUT_ROOT, tag, use_compile=use_compile)
    print(
        f"\n[TRAIN] Finished {len(records)} runs in {time.perf_counter() - t0:.1f}s.\n"
        f"  - JSON: {json_path}\n"
        f"  - CSV : {csv_path}\n"
        f"  - TXT : {txt_path}"
    )
    return records


if __name__ == "__main__":
    run_training_pipeline()