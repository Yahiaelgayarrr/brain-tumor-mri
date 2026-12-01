"""Training-loop pieces (D-010): mixed precision, warm-up + cosine schedule, early stopping, one epoch, prediction."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


def amp_dtype() -> torch.dtype:
    """bfloat16 if the GPU supports it, else float16 (then a GradScaler is needed), CLAUDE.md §3."""
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def autocast(device: torch.device, dtype: torch.dtype):
    """Mixed precision on CUDA; a no-op on CPU (tests)."""
    return torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda")


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Multiplier of the base lr at optimizer step ``step`` (0-based): linear warm-up to 1, then half a cosine down to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


class EarlyStopper:
    """Best epoch = highest val macro-F1, ties broken by lower val loss; stop after ``patience`` epochs without a new best."""

    def __init__(self, patience: int):
        self.patience = patience
        self.best_epoch: int | None = None
        self.best_f1, self.best_loss = -math.inf, math.inf
        self.bad_epochs = 0

    def update(self, epoch: int, val_f1: float, val_loss: float) -> bool:
        """Record one epoch; True if it is the new best (save the checkpoint)."""
        better = val_f1 > self.best_f1 or (val_f1 == self.best_f1 and val_loss < self.best_loss)
        if better:
            self.best_epoch, self.best_f1, self.best_loss, self.bad_epochs = epoch, val_f1, val_loss, 0
        else:
            self.bad_epochs += 1
        return better

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer,
    scheduler,
    scaler,
    device: torch.device,
    dtype: torch.dtype,
    n_classes: int,
    on_step=None,
) -> dict:
    """One pass over the training loader. Returns loss, predictions on the augmented batches, and the class counts actually seen."""
    model.train()
    total_loss, n_seen = 0.0, 0
    preds, labels, step_losses = [], [], []
    lr = optimizer.param_groups[0]["lr"]
    for step, (x, y, _) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, dtype):
            logits = model(x)
        loss = criterion(logits.float(), y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite training loss at step {step}")
        lr = optimizer.param_groups[0]["lr"]
        scaler.scale(loss).backward()  # the scaler is a pass-through unless float16 is used
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step_losses.append(float(loss.detach()))
        total_loss += step_losses[-1] * len(y)
        n_seen += len(y)
        preds.append(logits.detach().argmax(1).cpu())
        labels.append(y.cpu())
        if on_step:
            on_step(step)
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return {
        "loss": total_loss / n_seen,
        "step_losses": step_losses,
        "preds": preds,
        "labels": labels,
        "seen_per_class": np.bincount(labels, minlength=n_classes).tolist(),
        "lr": lr,
    }


@torch.no_grad()
def predict(
    model: nn.Module, loader, device: torch.device, dtype: torch.dtype
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Eval-mode forward pass: (float32 logits, labels or flags, basenames) in loader order. The loader must not shuffle."""
    model.eval()
    logits, labels, names = [], [], []
    for x, y, b in loader:
        with autocast(device, dtype):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(torch.as_tensor(y))
        names += list(b)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), names
