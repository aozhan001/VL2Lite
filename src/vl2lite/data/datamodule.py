"""PyTorch Lightning data module for VL2Lite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision.datasets import ImageFolder

try:
    from lightning.pytorch import LightningDataModule
except ImportError:  # pragma: no cover - compatibility with older installs
    from pytorch_lightning import LightningDataModule

from vl2lite.data.datasets import SyntheticImageClassificationDataset, has_explicit_split_dirs
from vl2lite.data.transforms import build_eval_transform, build_train_transform


class VL2LiteDataModule(LightningDataModule):
    """DataModule supporting synthetic smoke data and ImageFolder datasets."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.train_dataset: Dataset[tuple[torch.Tensor, int]] | None = None
        self.val_dataset: Dataset[tuple[torch.Tensor, int]] | None = None
        self.test_dataset: Dataset[tuple[torch.Tensor, int]] | None = None
        self.class_names: list[str] = []
        self.num_classes: int = int(cfg.num_classes)

    def setup(self, stage: str | None = None) -> None:
        """Create datasets for the requested stage."""

        if bool(self.cfg.use_synthetic):
            self._setup_synthetic()
            return

        self._setup_imagefolder()

    def train_dataloader(self) -> DataLoader[tuple[torch.Tensor, int]]:
        if self.train_dataset is None:
            raise RuntimeError("DataModule.setup('fit') must be called before train_dataloader().")
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader[tuple[torch.Tensor, int]]:
        if self.val_dataset is None:
            raise RuntimeError("Validation dataset is not available.")
        return self._loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader[tuple[torch.Tensor, int]]:
        if self.test_dataset is None:
            raise RuntimeError("Test dataset is not available.")
        return self._loader(self.test_dataset, shuffle=False)

    def _loader(self, dataset: Dataset[tuple[torch.Tensor, int]], shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=int(self.cfg.batch_size),
            shuffle=shuffle,
            num_workers=int(self.cfg.num_workers),
            pin_memory=bool(self.cfg.pin_memory),
        )

    def _setup_synthetic(self) -> None:
        train_transform = self._build_train_transform()
        eval_transform = self._build_eval_transform()
        class_names = self.cfg.class_names
        if class_names is None:
            self.class_names = [f"class_{idx}" for idx in range(int(self.cfg.num_classes))]
        else:
            self.class_names = list(class_names)
        self.num_classes = len(self.class_names)

        synthetic_cfg = self.cfg.synthetic
        self.train_dataset = SyntheticImageClassificationDataset(
            size=int(synthetic_cfg.train_size),
            num_classes=self.num_classes,
            image_size=int(self.cfg.image_size),
            transform=train_transform,
            seed=int(self.cfg.seed),
        )
        self.val_dataset = SyntheticImageClassificationDataset(
            size=int(synthetic_cfg.val_size),
            num_classes=self.num_classes,
            image_size=int(self.cfg.image_size),
            transform=eval_transform,
            seed=int(self.cfg.seed) + 10_000,
        )
        self.test_dataset = SyntheticImageClassificationDataset(
            size=int(synthetic_cfg.test_size),
            num_classes=self.num_classes,
            image_size=int(self.cfg.image_size),
            transform=eval_transform,
            seed=int(self.cfg.seed) + 20_000,
        )

    def _setup_imagefolder(self) -> None:
        root = Path(str(self.cfg.root)).expanduser()
        if not root.exists():
            raise FileNotFoundError(
                f"ImageFolder root does not exist: {root}. "
                "Use data.use_synthetic=true for smoke tests or set data.root."
            )

        train_transform = self._build_train_transform()
        eval_transform = self._build_eval_transform()

        if has_explicit_split_dirs(root):
            train_root = root / "train"
            val_root = root / "val"
            if not val_root.exists():
                val_root = root / "valid"
            test_root = root / "test"

            self.train_dataset = ImageFolder(train_root, transform=train_transform)
            self.class_names = list(self.train_dataset.classes)
            self.num_classes = len(self.class_names)
            self.val_dataset = ImageFolder(val_root, transform=eval_transform) if val_root.exists() else None
            self.test_dataset = ImageFolder(test_root, transform=eval_transform) if test_root.exists() else None

            if self.val_dataset is None:
                self.train_dataset, self.val_dataset = self._split_dataset(
                    ImageFolder(train_root, transform=train_transform),
                    train_transform=train_transform,
                    eval_transform=eval_transform,
                    root=train_root,
                )[:2]
            if self.test_dataset is None:
                self.test_dataset = self.val_dataset
            return

        train_dataset, val_dataset, test_dataset = self._split_dataset(
            ImageFolder(root, transform=train_transform),
            train_transform=train_transform,
            eval_transform=eval_transform,
            root=root,
        )
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.class_names = list(ImageFolder(root).classes)
        self.num_classes = len(self.class_names)

    def _split_dataset(
        self,
        base_dataset: ImageFolder,
        train_transform: Any,
        eval_transform: Any,
        root: Path,
    ) -> tuple[Subset, Subset, Subset]:
        ratios = [float(item) for item in self.cfg.train_val_test_split]
        if len(ratios) != 3:
            raise ValueError("data.train_val_test_split must contain three ratios.")
        total = len(base_dataset)
        train_len = max(1, int(total * ratios[0]))
        val_len = max(1, int(total * ratios[1])) if total >= 3 else 0
        test_len = total - train_len - val_len
        if test_len <= 0:
            test_len = max(1, total - train_len)
            val_len = total - train_len - test_len
        lengths = [train_len, max(0, val_len), max(0, test_len)]
        lengths[0] += total - sum(lengths)

        generator = torch.Generator().manual_seed(int(self.cfg.seed))
        subsets = random_split(range(total), lengths, generator=generator)
        train_indices = list(subsets[0])
        val_indices = list(subsets[1]) if lengths[1] > 0 else train_indices
        test_indices = list(subsets[2]) if lengths[2] > 0 else val_indices

        train_source = ImageFolder(root, transform=train_transform)
        eval_source = ImageFolder(root, transform=eval_transform)
        return (
            Subset(train_source, train_indices),
            Subset(eval_source, val_indices),
            Subset(eval_source, test_indices),
        )

    def _build_train_transform(self) -> Any:
        tcfg = self.cfg.transforms
        return build_train_transform(
            image_size=int(self.cfg.image_size),
            resize_size=int(tcfg.resize_size),
            mean=list(tcfg.mean),
            std=list(tcfg.std),
            horizontal_flip_prob=float(tcfg.horizontal_flip_prob),
        )

    def _build_eval_transform(self) -> Any:
        tcfg = self.cfg.transforms
        return build_eval_transform(
            image_size=int(self.cfg.image_size),
            resize_size=int(tcfg.resize_size),
            mean=list(tcfg.mean),
            std=list(tcfg.std),
        )
