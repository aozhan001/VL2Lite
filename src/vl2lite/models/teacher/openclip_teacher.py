"""Frozen OpenCLIP teacher wrapper."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TeacherOutput:
    """Feature bundle returned by the frozen teacher forward method."""

    image_features: torch.Tensor | None = None
    text_features: torch.Tensor | None = None


class OpenCLIPTeacher(nn.Module):
    """Frozen OpenCLIP teacher.

    Set ``mock=True`` for tests and smoke runs that must not download weights.
    Real reproduction runs should set ``mock=false`` and provide an OpenCLIP
    model/pretrained pair available in the local environment.
    """

    def __init__(
        self,
        model_name: str = "convnext_xxlarge",
        pretrained: str = "laion2b_s34b_b82k_augreg_soup",
        feature_dim: int | None = 1024,
        normalize: bool = True,
        mock: bool = False,
        cache_text_features: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.pretrained = pretrained
        self.feature_dim = int(feature_dim) if feature_dim is not None else 0
        self.normalize = bool(normalize)
        self.mock = bool(mock)
        self.cache_text_features = bool(cache_text_features)
        self._text_cache: dict[tuple[str, ...], torch.Tensor] = {}

        if self.mock:
            if self.feature_dim <= 0:
                self.feature_dim = 1024
            self.model = _MockOpenCLIP(self.feature_dim)
            self.tokenizer = None
        else:
            try:
                import open_clip
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise ImportError(
                    "open_clip_torch is required when teacher.mock=false. "
                    "Install requirements or use teacher.mock=true for smoke tests."
                ) from exc

            self.model, _, _ = open_clip.create_model_and_transforms(
                model_name=self.model_name,
                pretrained=self.pretrained,
            )
            self.tokenizer = open_clip.get_tokenizer(self.model_name)
            inferred_dim = _infer_openclip_feature_dim(self.model)
            if self.feature_dim <= 0:
                self.feature_dim = inferred_dim
            elif inferred_dim > 0 and inferred_dim != self.feature_dim:
                raise ValueError(
                    "Configured teacher.feature_dim does not match the OpenCLIP model output: "
                    f"{self.feature_dim} != {inferred_dim}. Set teacher.feature_dim={inferred_dim} "
                    "or null to infer it automatically."
                )

        self.freeze()

    def train(self, mode: bool = True) -> "OpenCLIPTeacher":
        """Keep the teacher in eval mode even when the parent module trains."""

        super().train(False)
        return self

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor | None = None,
        prompts: Sequence[str] | None = None,
    ) -> TeacherOutput:
        """Encode optional images/prompts with gradients disabled.

        This forward exists so accidental ``teacher(...)`` calls follow the same
        frozen/no-grad contract as ``encode_image`` and ``encode_text``.
        """

        image_features = self.encode_image(images) if images is not None else None
        text_features = self.encode_text(prompts) if prompts is not None else None
        return TeacherOutput(image_features=image_features, text_features=text_features)

    def freeze(self) -> None:
        """Freeze all teacher parameters and switch to eval mode."""

        for parameter in self.parameters():
            parameter.requires_grad = False
        super().train(False)

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images with no gradient through the VLM."""

        if images.ndim != 4:
            raise ValueError(f"images must have shape [batch, channels, height, width], got {tuple(images.shape)}.")
        self.freeze()
        with torch.no_grad():
            features = self.model.encode_image(images)
            features = self._maybe_normalize(features.float())
        return features.detach()

    @torch.no_grad()
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        """Encode prompts with no gradient through the VLM."""

        if isinstance(prompts, str) or len(prompts) == 0:
            raise ValueError("prompts must be a non-empty sequence of strings.")
        self.freeze()
        prompt_tuple = tuple(prompts)
        device = next(self.parameters()).device
        if self.cache_text_features and prompt_tuple in self._text_cache:
            cached = self._text_cache[prompt_tuple]
            return cached.to(device)

        with torch.no_grad():
            if self.mock:
                features = self.model.encode_text(prompt_tuple).to(device)
            else:
                if self.tokenizer is None:  # pragma: no cover - defensive
                    raise RuntimeError("OpenCLIP tokenizer is not initialized.")
                tokenized = self.tokenizer(list(prompt_tuple)).to(device)
                features = self.model.encode_text(tokenized)
            features = self._maybe_normalize(features.float().to(device))
            features = features.detach()

        if self.cache_text_features:
            self._text_cache[prompt_tuple] = features.detach().cpu()
        return features

    def _maybe_normalize(self, features: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            return F.normalize(features, dim=-1)
        return features


class _MockOpenCLIP(nn.Module):
    """Small deterministic teacher used only for tests and smoke runs."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.image_projection = nn.Linear(3, feature_dim, bias=False)
        nn.init.xavier_uniform_(self.image_projection.weight)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        pooled = images.mean(dim=(2, 3))
        return self.image_projection(pooled)

    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        vectors = [_hash_prompt_to_vector(prompt, self.feature_dim) for prompt in prompts]
        return torch.stack(vectors, dim=0)


def _hash_prompt_to_vector(prompt: str, feature_dim: int) -> torch.Tensor:
    """Map text to a deterministic pseudo-embedding for dependency-free tests."""

    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    values = []
    counter = 0
    while len(values) < feature_dim:
        block = hashlib.sha256(digest + counter.to_bytes(4, "little")).digest()
        values.extend((byte / 127.5) - 1.0 for byte in block)
        counter += 1
    return torch.tensor(values[:feature_dim], dtype=torch.float32)


def _infer_openclip_feature_dim(model: nn.Module) -> int:
    """Infer OpenCLIP's shared embedding dimension from common attributes."""

    candidates: list[int] = []
    for attr in ("output_dim", "embed_dim"):
        value = getattr(model, attr, None)
        if isinstance(value, int):
            candidates.append(value)

    visual = getattr(model, "visual", None)
    if visual is not None:
        for attr in ("output_dim", "embed_dim", "num_features"):
            value = getattr(visual, attr, None)
            if isinstance(value, int):
                candidates.append(value)

    text_projection = getattr(model, "text_projection", None)
    if isinstance(text_projection, torch.Tensor) and text_projection.ndim >= 2:
        candidates.append(int(text_projection.shape[-1]))

    projection = getattr(model, "proj", None)
    if isinstance(projection, torch.Tensor) and projection.ndim >= 2:
        candidates.append(int(projection.shape[-1]))

    for candidate in candidates:
        if candidate > 0:
            return int(candidate)
    raise RuntimeError(
        "Could not infer OpenCLIP feature dimension. Set teacher.feature_dim explicitly."
    )
