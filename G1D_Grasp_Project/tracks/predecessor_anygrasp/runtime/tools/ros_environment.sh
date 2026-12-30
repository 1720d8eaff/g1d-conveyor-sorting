#!/usr/bin/env bash
# Source with laptop or board. local_setup avoids chaining the old workspaces.
g1d_predecessor_environment() {
  local role="${1:?usage: source ros_environment.sh laptop-or-board}"
  local distro package prefix
  local workspace="$HOME/.local/share/g1d-predecessor/ros_ws"
  local -a packages
  case "$role" in
    laptop) distro=humble; packages=(g1_d_description g1_d_moveit_config g1_d_moveit_bridge) ;;
    board) distro=foxy; packages=(g1_d_state_bridge g1_d_trajectory_bridge service_interfaces rh56h1_udp_driver) ;;
    *) echo "Unknown predecessor role: $role" >&2; return 2 ;;
  esac
  if [[ ! -f "$workspace/install/local_setup.bash" ]]; then
    echo "Missing predecessor overlay: $workspace/install/local_setup.bash; run tracks/predecessor_anygrasp/install-ros $role" >&2
    return 1
  fi
  # Do not inherit same-named packages from the current route or shell overlays.
  unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH ROS_PACKAGE_PATH PYTHONPATH LD_LIBRARY_PATH
  local had_nounset=0
  [[ $- == *u* ]] && had_nounset=1 && set +u
  source "/opt/ros/$distro/setup.bash" || return
  if [[ "$role" == board && -f "$HOME/cyclonedds_ws/install/local_setup.bash" ]]; then
    source "$HOME/cyclonedds_ws/install/local_setup.bash" || return
  fi
  source "$workspace/install/local_setup.bash" || return
  (( had_nounset == 0 )) || set -u
  export G1D_PREDECESSOR_ROS_WS="$workspace"
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI="$HOME/cyclonedds_ws/cyclonedds.xml"
  export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0
  if [[ "$role" == board ]]; then
    export CYCLONEDDS_HOME="$HOME/cyclonedds_ws/install/cyclonedds"
    export PYTHONPATH="$HOME/unitree_sdk2_python${PYTHONPATH:+:$PYTHONPATH}"
  fi
  # Some reused colcon Python environments emit only pythonpath hooks for
  # ament_python packages. Register only our explicit installed package set.
  for package in "${packages[@]}"; do
    prefix="$workspace/install/$package"
    if [[ ! -f "$prefix/share/ament_index/resource_index/packages/$package" ]]; then
      echo "Missing predecessor package marker: $prefix" >&2
      return 1
    fi
    export AMENT_PREFIX_PATH="$prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
  done
  for package in "${packages[@]}"; do
    prefix="$(ros2 pkg prefix "$package")" || return
    if [[ "$prefix" != "$workspace/install/$package" ]]; then
      echo "Unexpected predecessor package source: $package -> $prefix" >&2
      return 1
    fi
  done
}
g1d_predecessor_environment "$@"
