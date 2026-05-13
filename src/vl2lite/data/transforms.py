"""Image transform builders."""

from __future__ import annotations

from collections.abc import Sequence

from torchvision import transforms


def build_train_transform(
    image_size: int,
    resize_size: int,
    mean: Sequence[float],
    std: Sequence[float],
    horizontal_flip_prob: float = 0.5,
) -> transforms.Compose:
    """Build the default training transform.

    TODO: The VL2Lite paper says data augmentation follows the experiments but
    does not fully specify the recipe. This conservative ImageNet-style recipe
    is a reproducible default.
    """

    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(horizontal_flip_prob),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_eval_transform(
    image_size: int,
    resize_size: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> transforms.Compose:
    """Build the default validation/test transform."""

    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
