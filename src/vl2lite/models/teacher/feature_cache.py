"""Simple tensor cache helpers for teacher features."""

from __future__ import annotations

from pathlib import Path

import torch


class FeatureCache:
    """Save and load precomputed feature tensors.

    This is intentionally small; full dataset-level caching can build on this
    without changing the training module API.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def get_path(self, key: str) -> Path:
        safe_key = key.replace("/", "_").replace("\\", "_")
        return self.root / f"{safe_key}.pt"

    def exists(self, key: str) -> bool:
        return self.get_path(key).exists()

    def load(self, key: str, map_location: str | torch.device = "cpu") -> torch.Tensor:
        return torch.load(self.get_path(key), map_location=map_location)

    def save(self, key: str, tensor: torch.Tensor) -> Path:
        path = self.get_path(key)
        torch.save(tensor.detach().cpu(), path)
        return path
