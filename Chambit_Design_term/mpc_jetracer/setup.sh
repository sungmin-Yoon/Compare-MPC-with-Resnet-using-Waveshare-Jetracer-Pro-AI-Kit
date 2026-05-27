#!/bin/bash
# ============================================================
# setup.sh — mpc_jetracer installer for Jetson Nano
#            (ROS Melodic, Ubuntu 18.04, Python 3)
#
# Usage:  scp the whole mpc_jetracer/ folder to the Jetson, then
#            ssh jetson@<IP>
#            cd ~/mpc_jetracer
#            bash setup.sh
# ============================================================
set -e

GREEN='\033[0;32m'; YELLOW='\033[0;33m'; RED='\033[0;31m'; NC='\033[0m'
log()  { echo -e "${GREEN}[setup]${NC} $*"; }
warn() { echo -e "${YELLOW}[setup]${NC} $*"; }
err()  { echo -e "${RED}[setup]${NC} $*" >&2; }

# ---- 0) ROS source ----------------------------------------------------------
if [ -z "${ROS_DISTRO}" ]; then
  if [ -f /opt/ros/melodic/setup.bash ]; then
    source /opt/ros/melodic/setup.bash
  else
    err "ROS Melodic not found at /opt/ros/melodic. Install ROS first."
    exit 1
  fi
fi
log "ROS_DISTRO=${ROS_DISTRO}"

CATKIN_WS="${CATKIN_WS:-$HOME/catkin_ws}"
SRC_DIR="$CATKIN_WS/src"
PKG_NAME="mpc_jetracer"
PKG_DIR="$SRC_DIR/$PKG_NAME"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
log "CATKIN_WS=$CATKIN_WS"
log "SCRIPT_DIR=$SCRIPT_DIR"

# ---- 1) catkin workspace init ----------------------------------------------
if [ ! -d "$SRC_DIR" ]; then
  log "creating catkin workspace at $CATKIN_WS"
  mkdir -p "$SRC_DIR"
  ( cd "$CATKIN_WS" && catkin_make )
fi

# ---- 2) Python deps ---------------------------------------------------------
log "checking Python deps ..."
PY=python3
ensure_pip_pkg() {
  local mod="$1"; local pip_name="${2:-$1}"
  if ! $PY -c "import $mod" >/dev/null 2>&1; then
    log "  installing $pip_name"
    pip3 install --user "$pip_name" 2>/dev/null \
      || pip3 install "$pip_name" --break-system-packages 2>/dev/null \
      || true
  else
    log "  $mod OK"
  fi
}
ensure_pip_pkg numpy
ensure_pip_pkg scipy
ensure_pip_pkg cv2 opencv-python
ensure_pip_pkg yaml pyyaml

if ! $PY -c "import dynamic_reconfigure" >/dev/null 2>&1; then
  warn "ros-${ROS_DISTRO}-dynamic-reconfigure missing."
  warn "  -> sudo apt-get install -y ros-${ROS_DISTRO}-dynamic-reconfigure"
fi
if ! $PY -c "from jetracer.nvidia_racecar import NvidiaRacecar" >/dev/null 2>&1; then
  warn "jetracer (NvidiaRacecar) not importable."
  warn "  -> git clone https://github.com/NVIDIA-AI-IOT/jetracer ~/jetracer"
  warn "  -> cd ~/jetracer && sudo python3 setup.py install"
fi

# ---- 3) Sync this folder into catkin_ws/src ---------------------------------
log "syncing $SCRIPT_DIR -> $PKG_DIR"
if [ -d "$PKG_DIR" ]; then
  warn "removing existing $PKG_DIR"
  rm -rf "$PKG_DIR"
fi
mkdir -p "$PKG_DIR"
( cd "$SCRIPT_DIR" && \
  tar -cf - --exclude='__pycache__' --exclude='*.pyc' --exclude='build' \
            --exclude='devel' --exclude='.git' . \
  | ( cd "$PKG_DIR" && tar -xf - ) )
find "$PKG_DIR" -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
find "$PKG_DIR" -type f -name '*.pyc' -delete 2>/dev/null || true

# ---- 4) Permissions ---------------------------------------------------------
log "setting executable permissions"
chmod +x "$PKG_DIR/scripts/"*.py
chmod +x "$PKG_DIR/cfg/"*.cfg
[ -f "$PKG_DIR/setup.sh" ] && chmod +x "$PKG_DIR/setup.sh"

# ---- 5) Build ---------------------------------------------------------------
log "catkin_make --pkg mpc_jetracer (then full ws make)"
cd "$CATKIN_WS"
catkin_make --pkg mpc_jetracer
catkin_make

# ---- 6) Camera calibration hint --------------------------------------------
echo ""
log "camera calibration auto-detect"
CAND_LIST=(
  "$HOME/catkin_ws/src/jetracer_ros/config/camera_calibration/cam_640x480.yaml"
  "$HOME/jetracer_ros/config/camera_calibration/cam_640x480.yaml"
  "$HOME/camera_calibration/cam_640x480.yaml"
  "$HOME/.ros/camera_info/csi_cam_0.yaml"
)
FOUND=""
for c in "${CAND_LIST[@]}"; do
  if [ -f "$c" ]; then FOUND="$c"; break; fi
done
if [ -n "$FOUND" ]; then
  log "  will auto-load: $FOUND"
else
  warn "  no calibration YAML found in any known path."
  warn "  Either run camera_calibration package, or pass:"
  warn "    roslaunch mpc_jetracer lane_only.launch \\"
  warn "        camera_calibration:=/full/path/to/your.yaml"
fi

cat <<EOF

${GREEN}========================= mpc_jetracer ready =========================${NC}

source $CATKIN_WS/devel/setup.bash

A) Lane detection tuning (NO motor)
   roslaunch mpc_jetracer lane_only.launch
   rosrun rqt_image_view rqt_image_view /lane/debug_img
   rosrun rqt_image_view rqt_image_view /lane/binary
   rosrun rqt_reconfigure rqt_reconfigure

B) Motor / servo sanity check
   # terminal 1
   roslaunch mpc_jetracer teleop.launch
   # terminal 2
   rosrun mpc_jetracer teleop_node.py
   # press k to perform an ESC kick test

C) Full autonomous drive
   # terminal 1
   roslaunch mpc_jetracer mpc_drive.launch
   # terminal 2 (KEEP separate for I2C safety)
   rosrun mpc_jetracer jetracer_driver.py

Remote monitoring (from PC on the same LAN as Jetson):
   export ROS_MASTER_URI=http://<JETSON_IP>:11311
   export ROS_IP=<PC_IP>
   rosrun rqt_image_view rqt_image_view /lane/debug_img
   rosrun rqt_reconfigure rqt_reconfigure
   rostopic echo /mpc/debug

See DEPLOY.md for the full step-by-step guide.
EOF
