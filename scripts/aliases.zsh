# Add to ~/.zshrc. The workspace folder is $PRINT_WS (default ~/robot_print_ws); if you cloned it under another name, e.g.
# ~/robot-print-ws, put   export PRINT_WS=~/robot-print-ws   above these lines.
alias env_print='source /opt/ros/jazzy/setup.zsh && cd ${PRINT_WS:-~/robot_print_ws} && source .venv/bin/activate && export PYTHONPATH=${PRINT_WS:-~/robot_print_ws}/.venv/lib/python3.12/site-packages:$PYTHONPATH && source install/setup.zsh'
# COMPAS side: plain venv, deliberately WITHOUT ROS sourced
alias env_slicer='cd ${PRINT_WS:-~/robot_print_ws} && source slicer/.venv/bin/activate'
