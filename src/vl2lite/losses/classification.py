"""Classification losses."""

from __future__ import annotations

import torch
from torch import nn


class ClassificationLoss(nn.Module):
    """Cross entropy classification loss."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.loss = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.loss(logits, labels)
