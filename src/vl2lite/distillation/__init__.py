"""Distillation utilities."""

from __future__ import annotations

__all__ = ["LossWeights", "LinearDynamicWeighting", "TextKnowledgeDistillationLoss", "VisualRKDLoss"]


def __getattr__(name: str):
    """Lazily expose distillation classes without importing torch too early."""

    if name in {"LossWeights", "LinearDynamicWeighting"}:
        from vl2lite.distillation.dynamic_weighting import LinearDynamicWeighting, LossWeights

        return {"LossWeights": LossWeights, "LinearDynamicWeighting": LinearDynamicWeighting}[name]
    if name == "TextKnowledgeDistillationLoss":
        from vl2lite.distillation.text_kd import TextKnowledgeDistillationLoss

        return TextKnowledgeDistillationLoss
    if name == "VisualRKDLoss":
        from vl2lite.distillation.visual_kd import VisualRKDLoss

        return VisualRKDLoss
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
