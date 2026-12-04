#!/bin/bash
# deploy/build.sh <release-dir>
# Run by /opt/spectrosurfer/bin/deploy on cnivoxel, as ralphh, from <release-dir>
# (/opt/spectrosurfer/releases/<version>). It builds the release in place.
# - The environment is only HOME, PATH, LANG and SPECTRO_VERSION, SPECTRO_RELEASE,
#   SPECTRO_PREFIX; ~/.bashrc is not read.
# - Write only inside <release-dir>: it becomes root-owned and read-only afterwards.
# - Without this file, deploy runs the same commands itself.
set -euo pipefail
rel=$1
cd "$rel/mrsi-lcmodel-pipeline"
export UV_PYTHON=/usr/bin/python3 UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
uv sync --locked --compile-bytecode --extra web --extra imaging --extra report --extra dev
.venv/bin/python -m compileall -q "$rel"
