"""Checkpoint benchmark helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkResult:
    """A single checkpoint benchmark row."""

    checkpoint: Path
    metrics: dict[str, float]


def summarize_results(results: list[BenchmarkResult]) -> list[dict[str, Any]]:
    """Convert benchmark results to serializable rows."""

    return [
        {
            "checkpoint": str(result.checkpoint),
            **result.metrics,
        }
        for result in results
    ]
