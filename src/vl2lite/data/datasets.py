"""Dataset helpers for ImageFolder and smoke-test synthetic data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


Transform = Callable[[Image.Image], torch.Tensor]


class SyntheticImageClassificationDataset(Dataset[tuple[torch.Tensor, int]]):
    """Deterministic synthetic image dataset used for fast training smoke tests."""

    def __init__(
        self,
        size: int,
        num_classes: int,
        image_size: int,
        transform: Transform | None = None,
        seed: int = 0,
    ) -> None:
        self.size = int(size)
        self.num_classes = int(num_classes)
        self.image_size = int(image_size)
        self.transform = transform
        self.seed = int(seed)
        self.classes = [f"class_{idx}" for idx in range(self.num_classes)]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rng = np.random.default_rng(self.seed + int(index))
        array = rng.integers(
            low=0,
            high=256,
            size=(self.image_size, self.image_size, 3),
            dtype=np.uint8,
        )
        image = Image.fromarray(array, mode="RGB")
        label = int(index % self.num_classes)
        if self.transform is not None:
            return self.transform(image), label
        tensor = torch.from_numpy(array).permute(2, 0, 1).float().div(255.0)
        return tensor, label


@dataclass(frozen=True)
class ImageFolderSplits:
    """Container for train/val/test datasets and class names."""

    train: Dataset[tuple[torch.Tensor, int]]
    val: Dataset[tuple[torch.Tensor, int]] | None
    test: Dataset[tuple[torch.Tensor, int]] | None
    class_names: list[str]


def has_explicit_split_dirs(root: str | Path) -> bool:
    """Return true when an ImageFolder root contains a train split directory."""

    root_path = Path(root)
    return (root_path / "train").is_dir()
