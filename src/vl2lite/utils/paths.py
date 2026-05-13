"""Path helpers."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return the repository root inferred from this file location."""

    return Path(__file__).resolve().parents[3]
