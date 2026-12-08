#!/usr/bin/env bash
# Python 3.9 venv for the COMPAS side (no ROS). Needs `uv` (https://docs.astral.sh/uv/) or conda.
set -eo pipefail
cd "$(dirname "$0")/.."
if command -v uv >/dev/null; then
  uv venv --python 3.9 slicer/.venv
  uv pip install --python slicer/.venv/bin/python -r slicer/requirements.txt
else
  echo "uv not found. Install it (curl -LsSf https://astral.sh/uv/install.sh | sh) or use conda:"
  echo "  conda create -n slicer39 python=3.9 && conda activate slicer39 && python -m pip install -r slicer/requirements.txt"
  exit 1
fi
slicer/.venv/bin/python -c "import compas, compas_slicer, numpy; print('compas', compas.__version__, '| numpy', numpy.__version__, '| compas_slicer OK')"
