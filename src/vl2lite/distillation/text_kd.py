"""Linguistic knowledge distillation loss.

This module implements the VL2Lite linguistic KD term from Eq. (10)-(12):

    cos_vlm = cosine(I_vlm, T_vlm)
    cos_lw = cosine(I_lw, T_vlm')
    L_txt = T^2 * KL(softmax(cos_lw / T), softmax(cos_vlm / T))

In PyTorch, KL is evaluated as ``kl_div(log_softmax(student), softmax(teacher))``.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TextKnowledgeDistillationLoss(nn.Module):
    """KL loss over image-text cosine similarity distributions.

    Implements Eq. (10)-(12). For each image, the teacher distribution is built
    from VLM image features against VLM text features. The student distribution
    is built from student visual features against condensed VLM text features.
    """

    def __init__(self, temperature: float = 2.0) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.temperature = float(temperature)

    def forward(
        self,
        student_image_features: torch.Tensor,
        teacher_image_features: torch.Tensor,
        teacher_text_features: torch.Tensor,
        condensed_text_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return Eq. (12) linguistic KD loss.

        Args:
            student_image_features: ``I_lw`` with shape ``[N, D_s]``.
            teacher_image_features: ``I_vlm`` with shape ``[N, D_t]``.
            teacher_text_features: ``T_vlm`` with shape ``[C, D_t]``.
            condensed_text_features: ``T_vlm'`` with shape ``[C, D_s]``.
        """

        _validate_text_kd_shapes(
            student_image_features=student_image_features,
            teacher_image_features=teacher_image_features,
            teacher_text_features=teacher_text_features,
            condensed_text_features=condensed_text_features,
        )
        teacher_logits = cosine_similarity_logits(teacher_image_features, teacher_text_features).detach()
        student_logits = cosine_similarity_logits(student_image_features, condensed_text_features)
        temperature = self.temperature
        student_log_prob = F.log_softmax(student_logits / temperature, dim=-1)
        teacher_prob = F.softmax(teacher_logits / temperature, dim=-1)
        return F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * (temperature**2)


def cosine_similarity_logits(image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
    """Compute Eq. (10)/(11) cosine similarities for all image-class pairs."""

    _validate_matrix(image_features, "image_features")
    _validate_matrix(text_features, "text_features")
    if image_features.shape[1] != text_features.shape[1]:
        raise ValueError(
            "image_features and text_features must have the same feature dimension: "
            f"{image_features.shape[1]} != {text_features.shape[1]}."
        )
    image_norm = F.normalize(image_features, dim=-1)
    text_norm = F.normalize(text_features, dim=-1)
    return image_norm @ text_norm.transpose(0, 1)


def _cosine_logits(image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
    """Backward-compatible alias for cosine similarity logits."""

    return cosine_similarity_logits(image_features, text_features)


def _validate_text_kd_shapes(
    student_image_features: torch.Tensor,
    teacher_image_features: torch.Tensor,
    teacher_text_features: torch.Tensor,
    condensed_text_features: torch.Tensor,
) -> None:
    _validate_matrix(student_image_features, "student_image_features")
    _validate_matrix(teacher_image_features, "teacher_image_features")
    _validate_matrix(teacher_text_features, "teacher_text_features")
    _validate_matrix(condensed_text_features, "condensed_text_features")
    if student_image_features.shape[0] != teacher_image_features.shape[0]:
        raise ValueError(
            "Student and teacher image feature batches must match: "
            f"{student_image_features.shape[0]} != {teacher_image_features.shape[0]}."
        )
    if teacher_text_features.shape[0] != condensed_text_features.shape[0]:
        raise ValueError(
            "Teacher and condensed text features must have the same number of classes: "
            f"{teacher_text_features.shape[0]} != {condensed_text_features.shape[0]}."
        )
    if teacher_image_features.shape[1] != teacher_text_features.shape[1]:
        raise ValueError(
            "Teacher image/text feature dimensions must match for Eq. (10): "
            f"{teacher_image_features.shape[1]} != {teacher_text_features.shape[1]}."
        )
    if student_image_features.shape[1] != condensed_text_features.shape[1]:
        raise ValueError(
            "Student image/condensed text feature dimensions must match for Eq. (11): "
            f"{student_image_features.shape[1]} != {condensed_text_features.shape[1]}."
        )


def _validate_matrix(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim != 2:
        raise ValueError(f"{name} must have shape [items, dim], got {tuple(tensor.shape)}.")
    if tensor.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one item.")
    if tensor.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature dimension.")
