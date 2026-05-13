"""PyTorch Lightning module for VL2Lite training."""

from __future__ import annotations

from itertools import chain
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

try:
    from lightning.pytorch import LightningModule
except ImportError:  # pragma: no cover - compatibility with older installs
    from pytorch_lightning import LightningModule

from vl2lite.data.prompts import build_class_prompts
from vl2lite.distillation.dynamic_weighting import LinearDynamicWeighting, LossWeights
from vl2lite.distillation.text_kd import TextKnowledgeDistillationLoss
from vl2lite.distillation.visual_kd import VisualRKDLoss
from vl2lite.losses.classification import ClassificationLoss
from vl2lite.losses.total_loss import VL2LiteTotalLoss
from vl2lite.models.heads.condensation import CondensationHead
from vl2lite.models.student.timm_student import StudentOutput, TimmStudent
from vl2lite.models.teacher.openclip_teacher import OpenCLIPTeacher
from vl2lite.training.metrics import ClassificationMetrics
from vl2lite.training.optimizer import build_optimizer, trainable_parameters
from vl2lite.training.scheduler import build_scheduler


class VL2LiteLightningModule(LightningModule):
    """LightningModule implementing VL2Lite's classification and KD losses."""

    def __init__(self, cfg: Any, class_names: list[str] | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.class_names = class_names or self._class_names_from_cfg()
        self.num_classes = len(self.class_names)
        self.save_hyperparameters(ignore=["class_names"])

        self.teacher = OpenCLIPTeacher(**self._as_kwargs(cfg.teacher))
        self.student = TimmStudent(
            model_name=str(cfg.student.model_name),
            num_classes=self.num_classes,
            pretrained=bool(cfg.student.get("pretrained", True)),
            drop_rate=float(cfg.student.get("drop_rate", 0.0)),
            global_pool=str(cfg.student.get("global_pool", "avg")),
            in_chans=int(cfg.student.get("in_chans", 3)),
        )

        condensation_cfg = cfg.loss.condensation
        teacher_dim = int(self.teacher.feature_dim)
        student_dim = int(self.student.feature_dim)
        self.image_condensation = CondensationHead(
            input_dim=teacher_dim,
            output_dim=student_dim,
            hidden_dim=int(condensation_cfg.hidden_dim),
            num_layers=int(condensation_cfg.num_layers),
            activation=str(condensation_cfg.activation),
            dropout=float(condensation_cfg.dropout),
        )
        self.text_condensation = CondensationHead(
            input_dim=teacher_dim,
            output_dim=student_dim,
            hidden_dim=int(condensation_cfg.hidden_dim),
            num_layers=int(condensation_cfg.num_layers),
            activation=str(condensation_cfg.activation),
            dropout=float(condensation_cfg.dropout),
        )

        self.classification_loss = ClassificationLoss(
            label_smoothing=float(cfg.loss.classification.label_smoothing)
        )
        self.visual_kd_loss = VisualRKDLoss()
        self.text_kd_loss = TextKnowledgeDistillationLoss(
            temperature=float(cfg.loss.text_kd.temperature)
        )
        weights_cfg = cfg.loss.weights
        self.weighting = LinearDynamicWeighting(
            initial_cls=float(weights_cfg.initial_cls),
            initial_visual=float(weights_cfg.initial_visual),
            initial_text=float(weights_cfg.initial_text),
            final_cls=float(weights_cfg.final_cls),
            dynamic=bool(weights_cfg.dynamic),
        )
        self.total_loss = VL2LiteTotalLoss()
        self.val_metrics = ClassificationMetrics(num_classes=self.num_classes)
        self.test_metrics = ClassificationMetrics(num_classes=self.num_classes)
        self.prompt_templates = list(cfg.prompts.templates)

        self.teacher.freeze()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Run inference with the student only."""

        return self.student(images).logits

    def on_train_start(self) -> None:
        """Assert that the teacher stays frozen."""

        self.teacher.freeze()
        if any(parameter.requires_grad for parameter in self.teacher.parameters()):
            raise RuntimeError("Teacher parameters must remain frozen during VL2Lite training.")

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Compute classification, visual KD, text KD, and total losses."""

        images, labels = batch
        student_output = self.student(images)
        classification_loss = self.classification_loss(student_output.logits, labels)

        with torch.no_grad():
            teacher_image_features = self.teacher.encode_image(images).detach()

        visual_loss = self._compute_visual_loss(
            student_output,
            teacher_image_features,
            classification_loss,
        )
        text_loss = self._compute_text_loss(
            student_output,
            teacher_image_features,
            classification_loss,
        )
        weights = self._effective_weights()
        breakdown = self.total_loss(classification_loss, visual_loss, text_loss, weights)

        self._log("train/loss", breakdown.total, prog_bar=True)
        self._log("train/loss_cls", breakdown.classification)
        self._log("train/loss_visual", breakdown.visual)
        self._log("train/loss_text", breakdown.text)
        self._log("train/lambda_cls", torch.tensor(weights.classification, device=images.device))
        self._log("train/lambda_visual", torch.tensor(weights.visual, device=images.device))
        self._log("train/lambda_text", torch.tensor(weights.text, device=images.device))
        return breakdown.total

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Evaluate student classification performance only."""

        images, labels = batch
        logits = self(images)
        loss = self.classification_loss(logits, labels)
        metrics = self.val_metrics(logits, labels)
        self._log("val/loss", loss, prog_bar=True)
        for name, value in metrics.items():
            self._log(f"val/{name}", value, prog_bar=name == "acc_top1")
        return loss

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Evaluate student classification performance only."""

        images, labels = batch
        logits = self(images)
        loss = self.classification_loss(logits, labels)
        metrics = self.test_metrics(logits, labels)
        self._log("test/loss", loss)
        for name, value in metrics.items():
            self._log(f"test/{name}", value)
        return loss

    def configure_optimizers(self) -> Any:
        """Build optimizer and scheduler from Hydra config."""

        optimizer = build_optimizer(trainable_parameters(self), self.cfg.trainer.optimizer)
        scheduler = build_scheduler(
            optimizer,
            self.cfg.trainer.scheduler,
            max_epochs=self._max_epochs_from_context(),
        )
        if scheduler is None:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def _compute_visual_loss(
        self,
        student_output: StudentOutput,
        teacher_image_features: torch.Tensor,
        reference_loss: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(self.cfg.loss.visual_kd.enabled):
            return reference_loss.new_zeros(())
        condensed_teacher_image = self.image_condensation(teacher_image_features)
        return self.visual_kd_loss(student_output.features, condensed_teacher_image)

    def _compute_text_loss(
        self,
        student_output: StudentOutput,
        teacher_image_features: torch.Tensor,
        reference_loss: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(self.cfg.loss.text_kd.enabled):
            return reference_loss.new_zeros(())
        teacher_text_features = self._encode_class_text_features(device=student_output.features.device)
        condensed_text_features = self.text_condensation(teacher_text_features)
        return self.text_kd_loss(
            student_image_features=student_output.features,
            teacher_image_features=teacher_image_features,
            teacher_text_features=teacher_text_features,
            condensed_text_features=condensed_text_features,
        )

    def _encode_class_text_features(self, device: torch.device) -> torch.Tensor:
        prompt_groups = build_class_prompts(self.class_names, templates=self.prompt_templates)
        flat_prompts = list(chain.from_iterable(prompt_groups))
        features = self.teacher.encode_text(flat_prompts).to(device)
        features = features.view(len(prompt_groups), len(prompt_groups[0]), -1)
        features = F.normalize(features.mean(dim=1), dim=-1)
        return features

    def _effective_weights(self) -> LossWeights:
        weights = self.weighting(epoch=int(self.current_epoch), max_epochs=self._max_epochs_from_context())
        cls = weights.classification
        visual = weights.visual if bool(self.cfg.loss.visual_kd.enabled) else 0.0
        text = weights.text if bool(self.cfg.loss.text_kd.enabled) else 0.0
        total = cls + visual + text
        if total <= 0:
            return LossWeights(1.0, 0.0, 0.0)
        return LossWeights(cls / total, visual / total, text / total)

    def _max_epochs_from_context(self) -> int:
        try:
            trainer = self.trainer
        except RuntimeError:
            trainer = None
        if trainer is not None and getattr(trainer, "max_epochs", None) is not None:
            return int(trainer.max_epochs)
        return int(self.cfg.trainer.lightning.max_epochs)

    def _class_names_from_cfg(self) -> list[str]:
        class_names = self.cfg.data.get("class_names", None)
        if class_names is not None:
            return list(class_names)
        return [f"class_{idx}" for idx in range(int(self.cfg.data.num_classes))]

    @staticmethod
    def _as_kwargs(cfg: Any) -> dict[str, Any]:
        return {key: cfg[key] for key in cfg.keys() if key != "name"}

    def _log(self, name: str, value: torch.Tensor, prog_bar: bool = False) -> None:
        try:
            self.log(name, value, prog_bar=prog_bar, on_step=False, on_epoch=True)
        except RuntimeError:
            pass
