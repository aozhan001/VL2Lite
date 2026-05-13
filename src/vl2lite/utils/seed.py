"""Reproducibility helpers."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, Torch, and Lightning when available."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        from lightning.pytorch import seed_everything as lightning_seed_everything
    except ImportError:  # pragma: no cover
        try:
            from pytorch_lightning import seed_everything as lightning_seed_everything
        except ImportError:
            return
    lightning_seed_everything(seed, workers=True)
