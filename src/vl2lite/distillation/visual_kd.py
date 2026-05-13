"""Visual relational knowledge distillation.

This module implements the VL2Lite visual KD term from Eq. (4)-(7):

    d_lw(i, j) = ||I_lw(x_i) - I_lw(x_j)||_2
    d_vlm'(i, j) = ||I_vlm'(x_i) - I_vlm'(x_j)||_2
    L_vis = (1 / N^2) * sum_i sum_j SmoothL1(d_lw(i, j) - d_vlm'(i, j))

The teacher image features passed here are expected to already be projected by
the image condensation layer, as in Eq. (2).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class VisualRKDLoss(nn.Module):
    """Pairwise-distance RKD loss used by VL2Lite.

    Implements Eq. (4)-(7): pairwise Euclidean distances in the student feature
    space are aligned to pairwise distances of condensed VLM image features via
    Smooth L1 loss.
    """

    def __init__(self, eps: float = 1e-12) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive.")
        self.eps = float(eps)

    def forward(self, student_features: torch.Tensor, teacher_features: torch.Tensor) -> torch.Tensor:
        """Return Eq. (6) visual distillation loss.

        Args:
            student_features: ``I_lw`` with shape ``[N, D_s]``.
            teacher_features: Condensed ``I_vlm'`` with shape ``[N, D_s]`` or
                any feature dimension compatible with distance computation.
        """

        _validate_feature_matrix(student_features, "student_features")
        _validate_feature_matrix(teacher_features, "teacher_features")
        if student_features.shape[0] != teacher_features.shape[0]:
            raise ValueError(
                "Student and teacher feature batches must have the same length: "
                f"{student_features.shape[0]} != {teacher_features.shape[0]}."
            )
        student_dist = pairwise_euclidean_distance(student_features, eps=self.eps)
        teacher_dist = pairwise_euclidean_distance(teacher_features, eps=self.eps)
        return F.smooth_l1_loss(student_dist, teacher_dist, reduction="mean")


def pairwise_euclidean_distance(features: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute Eq. (4)/(5) pairwise Euclidean distance matrix.

    The diagonal is exactly zero. Off-diagonal distances use a small clamp before
    ``sqrt`` to avoid numerical NaNs from tiny negative round-off values.
    """

    _validate_feature_matrix(features, "features")
    squared_norm = (features * features).sum(dim=1, keepdim=True)
    squared_dist = squared_norm + squared_norm.transpose(0, 1) - 2.0 * features @ features.transpose(0, 1)
    squared_dist = squared_dist.clamp_min(eps)
    distance = squared_dist.sqrt()
    eye = torch.eye(distance.shape[0], dtype=torch.bool, device=distance.device)
    return distance.masked_fill(eye, 0.0)


def _stable_pairwise_distance(features: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Backward-compatible alias for pairwise Euclidean distances."""

    return pairwise_euclidean_distance(features, eps=eps)


def _validate_feature_matrix(features: torch.Tensor, name: str) -> None:
    if features.ndim != 2:
        raise ValueError(f"{name} must have shape [batch, dim], got {tuple(features.shape)}.")
    if features.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample.")
    if features.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature dimension.")
