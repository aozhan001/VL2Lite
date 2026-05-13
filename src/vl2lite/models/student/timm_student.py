"""timm-backed lightweight student models."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from vl2lite.models.heads.classifier import ClassificationHead


@dataclass
class StudentOutput:
    """Output bundle from a student forward pass."""

    logits: torch.Tensor
    features: torch.Tensor


class TimmStudent(nn.Module):
    """Student backbone wrapper that returns logits and penultimate features."""

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        pretrained: bool = True,
        drop_rate: float = 0.0,
        global_pool: str = "avg",
        in_chans: int = 3,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_classes = int(num_classes)
        self.global_pool = global_pool

        if model_name == "tiny_cnn":
            self.backbone = _TinyCNN()
            self.feature_dim = self.backbone.feature_dim
        else:
            try:
                import timm
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise ImportError(
                    "timm is required for real student backbones. "
                    "Use model_name='tiny_cnn' for dependency-light tests."
                ) from exc
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                in_chans=int(in_chans),
                num_classes=0,
                global_pool=global_pool,
            )
            self.feature_dim = _infer_timm_feature_dim(self.backbone)
        self.classifier = ClassificationHead(self.feature_dim, self.num_classes, drop_rate=drop_rate)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return flattened student features."""

        if images.ndim != 4:
            raise ValueError(
                f"images must have shape [batch, channels, height, width], got {tuple(images.shape)}."
            )
        features = self.backbone(images)
        if features.ndim > 2:
            features = _pool_spatial_or_sequence_features(features)
        if features.ndim != 2:
            raise RuntimeError(
                f"Student backbone must return [batch, dim] features after pooling, got {tuple(features.shape)}."
            )
        return features

    def forward(self, images: torch.Tensor) -> StudentOutput:
        """Return logits and intermediate visual features."""

        features = self.forward_features(images)
        logits = self.classifier(features)
        return StudentOutput(logits=logits, features=features)


class _TinyCNN(nn.Module):
    """Small CNN for tests and smoke runs."""

    def __init__(self, feature_dim: int = 64) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)


def _infer_timm_feature_dim(backbone: nn.Module) -> int:
    """Infer the output feature dimension exposed by a timm classifier-free model."""

    for attr in ("num_features", "feature_dim", "embed_dim"):
        value = getattr(backbone, attr, None)
        if isinstance(value, int) and value > 0:
            return int(value)
    raise RuntimeError(
        "Could not infer timm student feature dimension. "
        "Expected backbone.num_features, backbone.feature_dim, or backbone.embed_dim."
    )


def _pool_spatial_or_sequence_features(features: torch.Tensor) -> torch.Tensor:
    """Pool common timm feature layouts into ``[batch, dim]``."""

    if features.ndim == 4:
        return features.mean(dim=(2, 3))
    if features.ndim == 3:
        return features.mean(dim=1)
    return torch.flatten(features, start_dim=1)
