"""Config helpers."""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig, OmegaConf


def to_container(cfg: DictConfig) -> dict[str, Any]:
    """Convert a DictConfig into a resolved dictionary."""

    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def print_config(cfg: DictConfig) -> None:
    """Print the resolved Hydra config."""

    print(OmegaConf.to_yaml(cfg, resolve=True))
