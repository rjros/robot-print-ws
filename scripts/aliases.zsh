# Add to ~/.zshrc (adjust the path if the workspace is not in ~/robot_print_ws)
alias env_print='source /opt/ros/jazzy/setup.zsh && cd ~/robot_print_ws && source .venv/bin/activate && export PYTHONPATH=~/robot_print_ws/.venv/lib/python3.12/site-packages:$PYTHONPATH && source install/setup.zsh'
# COMPAS side: plain venv, deliberately WITHOUT ROS sourced
alias env_slicer='cd ~/robot_print_ws && source slicer/.venv/bin/activate'
