#!/bin/bash
# ============================================================
# setup.sh — cnn_lstm_jetracer installer for Jetson Nano
#            (ROS Melodic, Ubuntu 18.04, Python 3, JetPack 4.6)
#
# Usage:  scp the whole cnn_lstm_jetracer/ folder to the Jetson, then
#            ssh jetson@<IP>
#            cd ~/cnn_lstm_jetracer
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
PKG_NAME="cnn_lstm_jetracer"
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
ensure_pip_pkg cv2 opencv-python
ensure_pip_pkg yaml pyyaml

# torch & torchvision: JetPack-specific wheels — do NOT auto-install
if ! $PY -c "import torch" >/dev/null 2>&1; then
  warn "PyTorch is NOT installed."
  warn "  Install JetPack-matched wheels manually (DO NOT use plain pip):"
  warn "    https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048"
  warn "  Example (JetPack 4.6 / Python 3.6):"
  warn "    wget https://nvidia.box.com/shared/static/p57jwntv436lfrd78inwl7iml6p13fzh.whl -O torch-1.8.0-cp36-cp36m-linux_aarch64.whl"
  warn "    sudo pip3 install Cython"
  warn "    sudo pip3 install numpy torch-1.8.0-cp36-cp36m-linux_aarch64.whl"
  warn "    sudo apt-get install libopenblas-base libopenmpi-dev libomp-dev"
  warn "  then torchvision (build from source):"
  warn "    sudo apt-get install libjpeg-dev zlib1g-dev libpython3-dev libavcodec-dev libavformat-dev libswscale-dev"
  warn "    git clone --branch v0.9.0 https://github.com/pytorch/vision torchvision"
  warn "    cd torchvision && export BUILD_VERSION=0.9.0 && sudo python3 setup.py install"
fi

if ! $PY -c "from torch2trt import torch2trt" >/dev/null 2>&1; then
  warn "torch2trt is NOT installed (required for TensorRT export)."
  warn "  -> git clone https://github.com/NVIDIA-AI-IOT/torch2trt ~/torch2trt"
  warn "  -> cd ~/torch2trt && sudo python3 setup.py install --plugins"
fi

if ! $PY -c "import dynamic_reconfigure" >/dev/null 2>&1; then
  warn "ros-${ROS_DISTRO}-dynamic-reconfigure missing."
  warn "  -> sudo apt-get install -y ros-${ROS_DISTRO}-dynamic-reconfigure"
fi

if ! $PY -c "from jetracer.nvidia_racecar import NvidiaRacecar" >/dev/null 2>&1; then
  warn "jetracer (NvidiaRacecar) not importable."
  warn "  -> git clone https://github.com/NVIDIA-AI-IOT/jetracer ~/jetracer"
  warn "  -> cd ~/jetracer && sudo python3 setup.py install"
fi

if ! $PY -c "import jetcam" >/dev/null 2>&1; then
  warn "jetcam not importable (used for the original interactive notebook only)."
  warn "  -> git clone https://github.com/NVIDIA-AI-IOT/jetcam ~/jetcam"
  warn "  -> cd ~/jetcam && sudo python3 setup.py install"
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

# ---- 5) Models directory hint ----------------------------------------------
mkdir -p "$PKG_DIR/models"
if [ ! -f "$PKG_DIR/models/road_following_model.pth" ]; then
  warn "models/road_following_model.pth not found in the synced tree."
  warn "  This is the GitHub reference checkpoint."
  warn "  Either drop the file into ~/cnn_lstm_jetracer/models/ before running,"
  warn "  or fetch it inside Jupyter when training:"
  warn "    git clone --depth 1 https://github.com/aadil0405/Nvidia-JetRacer-Pro-AI-kit ~/jetracer_ref"
  warn "  (the GitHub repo holds the notebooks; the .pth is produced by"
  warn "   running interactive_regression.ipynb against the same XYDataset)."
fi

# ---- 6) Build ---------------------------------------------------------------
log "catkin_make --pkg cnn_lstm_jetracer (then full ws make)"
cd "$CATKIN_WS"
catkin_make --pkg cnn_lstm_jetracer
catkin_make

cat <<EOF

${GREEN}====================== cnn_lstm_jetracer ready ======================${NC}

source $CATKIN_WS/devel/setup.bash

A) Camera + inference only (NO motor — safe live test)
   roslaunch cnn_lstm_jetracer infer_only.launch \\
       model_type:=cnn \\
       model_path:=\$HOME/cnn_lstm_jetracer/models/road_following_model.pth
   # in another terminal:
   rostopic echo /cnnlstm/debug
   rostopic echo /cnnlstm/metrics

B) Motor / servo sanity check
   roslaunch cnn_lstm_jetracer teleop.launch
   rosrun  cnn_lstm_jetracer  teleop_node.py
   #  w/s=throttle  a/d=steer  space=stop  k=ESC kick test

C) Full autonomous drive  (CNN backbone, GitHub pre-trained weights)
   # terminal 1
   roslaunch cnn_lstm_jetracer cnnlstm_drive.launch \\
       model_type:=cnn \\
       model_path:=\$HOME/cnn_lstm_jetracer/models/road_following_model.pth
   # terminal 2 (KEEP separate for I2C safety)
   rosrun cnn_lstm_jetracer jetracer_driver.py

D) Additional training (fine-tune on top of GitHub checkpoint)
   rosrun cnn_lstm_jetracer train_cnn_lstm.py \\
     --data \$HOME/cnn_lstm_jetracer/data/road_following_A \\
     --pretrained \$HOME/cnn_lstm_jetracer/models/road_following_model.pth \\
     --epochs 30 --batch-size 8 --lr 1e-4 \\
     --out \$HOME/cnn_lstm_jetracer/models/cnn_finetuned.pth

E) TensorRT export (FP16)  - ON THE JETSON ONLY
   rosrun cnn_lstm_jetracer export_tensorrt.py \\
     --weights \$HOME/cnn_lstm_jetracer/models/cnn_finetuned.pth \\
     --out     \$HOME/cnn_lstm_jetracer/models/cnn_finetuned_trt.pth

F) Compare with MPC bag  (anywhere ROS is sourced)
   rosrun cnn_lstm_jetracer metrics_compare.py \\
     --mpc lap_mpc.bag --cnn_lstm lap_cnnlstm.bag --out compare.csv

See DEPLOY.md for the full step-by-step guide.
EOF
