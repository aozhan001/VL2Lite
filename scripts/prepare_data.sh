#!/usr/bin/env bash
set -euo pipefail

cat <<'MSG'
Dataset preparation is dataset-specific.

Expected generic ImageFolder layout:
  data/<dataset>/train/<class_name>/*.jpg
  data/<dataset>/val/<class_name>/*.jpg
  data/<dataset>/test/<class_name>/*.jpg

TODO: Add official preparation logic for CUB-200-2011, FGVC-Aircraft,
Oxford-IIIT Pet, Stanford Cars, DTD, NABirds, Caltech-101, and Caltech-256.
MSG
