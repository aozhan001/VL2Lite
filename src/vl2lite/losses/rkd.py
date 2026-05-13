"""Compatibility wrapper for RKD loss."""

from vl2lite.distillation.visual_kd import VisualRKDLoss as PairwiseDistanceRKD

__all__ = ["PairwiseDistanceRKD"]
