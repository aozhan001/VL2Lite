"""Ablation preset names."""

from __future__ import annotations


ABLATION_PRESETS = {
    "classification_only": "loss=classification_only",
    "no_visual_kd": "loss=no_visual_kd",
    "no_text_kd": "loss=no_text_kd",
    "full_vl2lite": "loss=vl2lite",
}
