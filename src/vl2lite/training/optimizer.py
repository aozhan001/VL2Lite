"""Optimizer builders."""

from __future__ import annotations

from typing import Any

from torch import nn
from torch.optim import AdamW, Optimizer, SGD


def build_optimizer(parameters: Any, cfg: Any) -> Optimizer:
    """Build an optimizer from config."""

    name = str(cfg.name).lower()
    if name == "sgd":
        return SGD(
            parameters,
            lr=float(cfg.lr),
            momentum=float(cfg.get("momentum", 0.9)),
            weight_decay=float(cfg.get("weight_decay", 0.0)),
        )
    if name == "adamw":
        return AdamW(
            parameters,
            lr=float(cfg.lr),
            weight_decay=float(cfg.get("weight_decay", 0.0)),
        )
    raise ValueError(f"Unsupported optimizer: {cfg.name}")


def trainable_parameters(module: nn.Module) -> list[nn.Parameter]:
    """Return parameters that require gradients."""

    return [parameter for parameter in module.parameters() if parameter.requires_grad]
