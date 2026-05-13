"""Loss weighting schedules for VL2Lite."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LossWeights:
    """Weights for VL2Lite loss terms."""

    classification: float
    visual: float
    text: float

    def normalized(self) -> "LossWeights":
        """Return a copy normalized to satisfy Eq. (13)'s sum-to-one constraint."""

        total = self.classification + self.visual + self.text
        if total <= 0:
            return LossWeights(1.0, 0.0, 0.0)
        return LossWeights(
            classification=self.classification / total,
            visual=self.visual / total,
            text=self.text / total,
        )


class LinearDynamicWeighting:
    """Linear fallback for the paper's dynamic weighting description.

    TODO: The paper states that ``lambda_cls`` gradually increases, but does not
    specify the exact schedule. This linear schedule is a documented default. It
    preserves the paper's initial ratio between visual and text KD while shifting
    mass from KD to classification.
    """

    def __init__(
        self,
        initial_cls: float,
        initial_visual: float,
        initial_text: float,
        final_cls: float,
        dynamic: bool = True,
    ) -> None:
        self.initial = LossWeights(
            float(initial_cls),
            float(initial_visual),
            float(initial_text),
        ).normalized()
        self.final_cls = float(final_cls)
        self.dynamic = bool(dynamic)
        if self.final_cls < 0:
            raise ValueError("final_cls must be non-negative.")

    def __call__(self, epoch: int, max_epochs: int) -> LossWeights:
        if not self.dynamic or max_epochs <= 1:
            return self.initial.normalized()
        progress = min(max(float(epoch) / float(max_epochs - 1), 0.0), 1.0)
        cls = self.initial.classification + progress * (self.final_cls - self.initial.classification)
        remaining = max(0.0, 1.0 - cls)
        kd_initial = self.initial.visual + self.initial.text
        if kd_initial <= 0:
            return LossWeights(1.0, 0.0, 0.0)
        visual = remaining * (self.initial.visual / kd_initial)
        text = remaining * (self.initial.text / kd_initial)
        return LossWeights(cls, visual, text).normalized()

    @staticmethod
    def _normalized(weights: LossWeights) -> LossWeights:
        """Backward-compatible normalization helper."""

        return weights.normalized()
