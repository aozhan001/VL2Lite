"""Learning-rate scheduler builders."""

from __future__ import annotations

from typing import Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler


def build_scheduler(optimizer: Optimizer, cfg: Any, max_epochs: int) -> LRScheduler | None:
    """Build a scheduler from config."""

    name = str(cfg.name).lower()
    if name in {"none", "null"}:
        return None
    if name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(max_epochs)),
            eta_min=float(cfg.get("min_lr", 0.0)),
        )
    raise ValueError(f"Unsupported scheduler: {cfg.name}")
