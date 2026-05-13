"""Total VL2Lite loss composition."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from vl2lite.distillation.dynamic_weighting import LossWeights


@dataclass
class LossBreakdown:
    """Loss values from one training step."""

    total: torch.Tensor
    classification: torch.Tensor
    visual: torch.Tensor
    text: torch.Tensor
    weights: LossWeights


class VL2LiteTotalLoss(nn.Module):
    """Weighted composition of classification, visual KD, and text KD losses.

    Implements Eq. (13):

        L_total = lambda_cls * L_cls + lambda_vis * L_vis + lambda_txt * L_txt

    The provided weights are normalized before composition to keep the
    sum-to-one constraint from the paper, while preserving the public call
    signature used by the Lightning module.
    """

    def __init__(self, normalize_weights: bool = True) -> None:
        super().__init__()
        self.normalize_weights = bool(normalize_weights)

    def forward(
        self,
        classification_loss: torch.Tensor,
        visual_loss: torch.Tensor,
        text_loss: torch.Tensor,
        weights: LossWeights,
    ) -> LossBreakdown:
        weights = weights.normalized() if self.normalize_weights else weights
        self._validate_loss_tensor(classification_loss, "classification_loss")
        self._validate_loss_tensor(visual_loss, "visual_loss")
        self._validate_loss_tensor(text_loss, "text_loss")
        total = (
            weights.classification * classification_loss
            + weights.visual * visual_loss
            + weights.text * text_loss
        )
        return LossBreakdown(
            total=total,
            classification=classification_loss,
            visual=visual_loss,
            text=text_loss,
            weights=weights,
        )

    @staticmethod
    def _validate_loss_tensor(loss: torch.Tensor, name: str) -> None:
        if loss.ndim != 0:
            raise ValueError(f"{name} must be a scalar tensor, got shape {tuple(loss.shape)}.")
