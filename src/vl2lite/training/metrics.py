"""Metric wrappers."""

from __future__ import annotations

import torch
from torch import nn


class ClassificationMetrics(nn.Module):
    """Top-1 and top-k accuracy metrics.

    Uses torchmetrics when available, while keeping a small tensor fallback for
    environments where torchmetrics is not installed yet.
    """

    def __init__(self, num_classes: int, top_k: int = 5) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.top_k = min(int(top_k), self.num_classes)
        try:
            from torchmetrics.classification import MulticlassAccuracy
        except ImportError:  # pragma: no cover - dependency fallback
            self.top1 = None
            self.topk = None
        else:
            self.top1 = MulticlassAccuracy(num_classes=self.num_classes, top_k=1, average="micro")
            self.topk = MulticlassAccuracy(
                num_classes=self.num_classes,
                top_k=self.top_k,
                average="micro",
            )

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.top1 is not None and self.topk is not None:
            return {
                "acc_top1": self.top1(logits, labels),
                f"acc_top{self.top_k}": self.topk(logits, labels),
            }
        return {
            "acc_top1": _topk_accuracy(logits, labels, k=1),
            f"acc_top{self.top_k}": _topk_accuracy(logits, labels, k=self.top_k),
        }


def _topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int) -> torch.Tensor:
    _, indices = logits.topk(k=min(k, logits.shape[1]), dim=1)
    correct = indices.eq(labels.view(-1, 1)).any(dim=1).float()
    return correct.mean()
