"""Temperature-scaled KL divergence."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TemperatureKLDivergence(nn.Module):
    """Standard temperature-scaled KL used for distillation."""

    def __init__(self, temperature: float = 2.0) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        student_log_prob = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_prob = F.softmax(teacher_logits / self.temperature, dim=-1)
        return F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * (self.temperature**2)
