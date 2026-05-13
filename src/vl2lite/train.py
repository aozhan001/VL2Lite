"""Training entrypoint for VL2Lite."""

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
    from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
except ImportError:  # pragma: no cover - compatibility with older installs
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger

from vl2lite.data.datamodule import VL2LiteDataModule
from vl2lite.models.lit_module import VL2LiteLightningModule
from vl2lite.utils.seed import seed_everything


def run_training(cfg: DictConfig) -> None:
    """Run a full Lightning training job from Hydra config."""

    seed_everything(int(cfg.seed))
    datamodule = VL2LiteDataModule(cfg.data)
    datamodule.setup("fit")

    model = VL2LiteLightningModule(cfg, class_names=datamodule.class_names)
    trainer = _build_trainer(cfg)
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("checkpoint"))


def _build_trainer(cfg: DictConfig) -> Trainer:
    lightning_kwargs: dict[str, Any] = OmegaConf.to_container(
        cfg.trainer.lightning,
        resolve=True,
    )  # type: ignore[assignment]
    callbacks = []
    if bool(lightning_kwargs.get("enable_checkpointing", True)):
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(cfg.paths.checkpoint_dir),
                monitor=str(cfg.trainer.checkpoint.monitor),
                mode=str(cfg.trainer.checkpoint.mode),
                save_top_k=int(cfg.trainer.checkpoint.save_top_k),
                save_last=bool(cfg.trainer.checkpoint.save_last),
                filename="{epoch:03d}",
                auto_insert_metric_name=False,
            )
        )
    callbacks.append(LearningRateMonitor(logging_interval="epoch"))
    logger = CSVLogger(save_dir=str(cfg.paths.log_dir), name=str(cfg.task_name))
    return Trainer(callbacks=callbacks, logger=logger, **lightning_kwargs)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra main."""

    run_training(cfg)


if __name__ == "__main__":
    main()
