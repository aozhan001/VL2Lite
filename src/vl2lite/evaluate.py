"""Evaluation entrypoint for VL2Lite checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":  # pragma: no cover - script execution path
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import hydra
from omegaconf import DictConfig, OmegaConf

try:
    from lightning.pytorch import Trainer
    from lightning.pytorch.loggers import CSVLogger
except ImportError:  # pragma: no cover
    from pytorch_lightning import Trainer
    from pytorch_lightning.loggers import CSVLogger

from vl2lite.data.datamodule import VL2LiteDataModule
from vl2lite.models.lit_module import VL2LiteLightningModule
from vl2lite.utils.seed import seed_everything


def run_evaluation(cfg: DictConfig) -> list[dict[str, Any]]:
    """Evaluate a checkpoint on the configured test split."""

    checkpoint = cfg.get("checkpoint")
    if checkpoint is None:
        raise ValueError("Set checkpoint=/path/to/model.ckpt for evaluation.")

    seed_everything(int(cfg.seed))
    datamodule = VL2LiteDataModule(cfg.data)
    datamodule.setup("test")
    model = VL2LiteLightningModule.load_from_checkpoint(
        checkpoint_path=str(checkpoint),
        cfg=cfg,
        class_names=datamodule.class_names,
    )
    lightning_kwargs: dict[str, Any] = OmegaConf.to_container(
        cfg.trainer.lightning,
        resolve=True,
    )  # type: ignore[assignment]
    lightning_kwargs["enable_checkpointing"] = False
    logger = CSVLogger(save_dir=str(cfg.paths.log_dir), name=f"{cfg.task_name}_eval")
    trainer = Trainer(logger=logger, **lightning_kwargs)
    return trainer.test(model=model, datamodule=datamodule)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra main."""

    run_evaluation(cfg)


if __name__ == "__main__":
    main()
