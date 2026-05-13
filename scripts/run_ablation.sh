#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-src}"

python -m vl2lite.train loss=classification_only "$@"
python -m vl2lite.train loss=no_visual_kd "$@"
python -m vl2lite.train loss=no_text_kd "$@"
python -m vl2lite.train loss=vl2lite "$@"
