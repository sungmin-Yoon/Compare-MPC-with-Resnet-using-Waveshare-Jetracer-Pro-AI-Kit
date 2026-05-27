# -*- coding: utf-8 -*-
"""
utils.py — preprocessing, ROS Image conversion, and apex->control geometry.

The preprocessing pipeline is identical to the GitHub reference repo so that
the released ``road_following_model.pth`` checkpoint can be reused without
re-training:

    BGR (HxWx3) -> RGB -> resize 224x224 -> /255 -> Normalize(ImageNet stats)

The Normalize mean/std come from the original `utils.py` in
https://github.com/NVIDIA-AI-IOT/jetracer (`mean=[0.485,0.456,0.406]`,
`std=[0.229,0.224,0.225]`).
"""
from __future__ import absolute_import, division, print_function

import cv2
import numpy as np

try:
    import torch
    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ============================================================================
#  ROS sensor_msgs/Image  <->  numpy BGR  (no cv_bridge dependency)
# ============================================================================
def imgmsg_to_cv2(msg):
    enc = msg.encoding
    if enc == 'bgr8':
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(
            msg.height, msg.width, 3).copy()
    if enc == 'rgb8':
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            msg.height, msg.width, 3)
        return cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    if enc in ('mono8', '8UC1'):
        g = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            msg.height, msg.width)
        return cv2.cvtColor(g.copy(), cv2.COLOR_GRAY2BGR)
    ch = max(1, msg.step // max(msg.width, 1))
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(
        msg.height, msg.width, ch)
    if ch >= 3:
        return arr[:, :, :3].copy()
    return cv2.cvtColor(arr[:, :, 0].copy(), cv2.COLOR_GRAY2BGR)


def cv2_to_imgmsg(frame, header_stamp=None, encoding='bgr8'):
    from sensor_msgs.msg import Image
    msg = Image()
    if header_stamp is not None:
        msg.header.stamp = header_stamp
    msg.header.frame_id = 'camera_link'
    msg.height, msg.width = frame.shape[:2]
    msg.encoding = encoding
    ch = 1 if encoding in ('mono8', '8UC1') else 3
    msg.step = msg.width * ch
    msg.data = frame.tobytes()
    return msg


# ============================================================================
#  Image preprocessing (matches jetcam/utils.preprocess in the source repo)
# ============================================================================
def preprocess_bgr(image_bgr, size=(224, 224)):
    """BGR (HxWx3, uint8) -> normalised numpy CHW float32 in shape (3,H,W)."""
    if image_bgr is None:
        raise ValueError("preprocess_bgr: image is None")
    if image_bgr.shape[:2] != (size[0], size[1]):
        image_bgr = cv2.resize(image_bgr, (size[1], size[0]),
                               interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    # HWC -> CHW
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def preprocess_bgr_to_tensor(image_bgr, size=(224, 224), device='cpu',
                             dtype='float32'):
    """Return a (1, 3, H, W) torch tensor on `device`."""
    if not _HAS_TORCH:
        raise ImportError(
            "preprocess_bgr_to_tensor: PyTorch is not available in this "
            "environment.")
    arr = preprocess_bgr(image_bgr, size=size)
    t = torch.from_numpy(arr).unsqueeze(0)
    if dtype == 'float16':
        t = t.half()
    t = t.to(device, non_blocking=True)
    return t


# ============================================================================
#  apex (x, y) -> control / metric domain
# ============================================================================
def smoothstep(x, edge0=0.0, edge1=1.0):
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-9)))
    return t * t * (3.0 - 2.0 * t)


def apex_to_cte_epsi(x, y, lane_width_m=0.30, lookahead_m=0.35,
                     img_aspect=1.0):
    """Convert the normalised apex (x, y) ∈ [-1, 1] predicted by the model
    into:
      * cte_m     — lateral error w.r.t. the lane center at look-ahead [m]
      * epsi_rad  — heading error w.r.t. the lane tangent at look-ahead [rad]

    The reference repo trains the network so that x is the apex x-coordinate
    in normalised image space. For a forward-mounted camera and a lane of
    width `lane_width_m`, the apex deviation roughly corresponds to:

        cte_m  ≈ x * (lane_width_m / 2)

    The heading error is harder to estimate from a single frame; we use the
    geometric approximation:

        epsi_rad ≈ atan2(x * (lane_width_m / 2), lookahead_m)

    which is the angle the car would need to point at to reach the apex.

    These quantities are *estimates* — the goal here is **not** to match the
    ground-truth CTE/EPSI of MPC, but to log a directly-comparable indicator
    on the same scale so that one can plot RMS/MAX statistics across the
    two controllers.
    """
    x = float(np.clip(x, -1.5, 1.5))
    lat = 0.5 * float(lane_width_m) * x
    cte_m = lat
    epsi_rad = float(np.arctan2(lat, max(float(lookahead_m), 1e-3)))
    return cte_m, epsi_rad


# ============================================================================
#  steering / throttle helpers
# ============================================================================
def x_to_steer_norm(x_pred, steer_gain=1.0, steer_bias=0.0, invert=False,
                    clip=1.0):
    """Map the model's normalised x prediction to a -1..1 steering command.
    The defaults match `road_following.ipynb` (`STEERING_GAIN=1.0`,
    `STEERING_BIAS=-0.05` was their tuned bias)."""
    s = float(x_pred) * float(steer_gain) + float(steer_bias)
    if invert:
        s = -s
    return float(np.clip(s, -clip, clip))


def curvature_throttle(steer_norm, cte_est, lane_curv=0.0,
                       v_max=0.80, v_min=0.45,
                       steer_pen=0.55, cte_pen=0.40, curv_pen=0.40,
                       max_steer=1.0):
    """Open-loop throttle scheduler — mirrors `CurvatureThrottle` in
    mpc_jetracer so that the two controllers can be compared on the same
    speed envelope. Slows down for high |steer|, |cte|, and |curv|.
    Output is normalised throttle intent in [0, 1].
    """
    s = abs(float(steer_norm)) / max(float(max_steer), 1e-6)
    c = abs(float(cte_est))
    k = abs(float(lane_curv))
    s_pen = smoothstep(s,  0.10, 0.90) * float(steer_pen)
    c_pen = smoothstep(c,  0.01, 0.10) * float(cte_pen)
    k_pen = smoothstep(k,  0.50, 5.00) * float(curv_pen)
    pen = min(1.0, s_pen + c_pen + k_pen)
    thr = float(v_max) - (float(v_max) - float(v_min)) * pen
    return float(np.clip(thr, 0.0, 1.0))


# ============================================================================
#  simple ring buffer for sequence inference / streaming metrics
# ============================================================================
class FrameRingBuffer(object):
    def __init__(self, capacity):
        self.capacity = int(capacity)
        self._buf = []

    def push(self, x):
        self._buf.append(x)
        if len(self._buf) > self.capacity:
            self._buf.pop(0)

    def full(self):
        return len(self._buf) >= self.capacity

    def list(self):
        return list(self._buf)

    def __len__(self):
        return len(self._buf)
