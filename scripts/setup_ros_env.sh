#!/usr/bin/env bash
# Workspace-local venv for the ROS side (same pattern as health_monitor_ws). ROS Jazzy => Python 3.12.
# Run once from a fresh terminal; then `colcon build` (see README).
set -eo pipefail
cd "$(dirname "$0")/.."
# ROS and venv setup scripts read unset variables, so no `set -u` here
source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
python -m pip install -q pytest ruckig
echo "venv ready: $(python --version) at $VIRTUAL_ENV"
