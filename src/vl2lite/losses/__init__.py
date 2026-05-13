"""Loss functions."""

from vl2lite.losses.classification import ClassificationLoss
from vl2lite.losses.kl import TemperatureKLDivergence
from vl2lite.losses.rkd import PairwiseDistanceRKD
from vl2lite.losses.total_loss import LossBreakdown, VL2LiteTotalLoss

__all__ = [
    "ClassificationLoss",
    "LossBreakdown",
    "PairwiseDistanceRKD",
    "TemperatureKLDivergence",
    "VL2LiteTotalLoss",
]
