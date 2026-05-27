#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cnnlstm_inference_node.py

Subscribes  /csi_cam_0/image_raw  (sensor_msgs/Image, bgr8)
Publishes   /jetracer/cmd         [steer_norm (-1..1), throttle_norm (0..1)]
            /cnnlstm/debug        [steer_norm, throttle, cte_est, epsi_est,
                                    raw_x, latency_ms, fps, conf]
            /cnnlstm/metrics      stringified metric snapshot (1 Hz)

Pipeline
--------
  /image_raw ─► preprocess (224x224 + ImageNet normalise)
              ─► model.forward (or model.step for cnn_lstm — stateful)
              ─► x_norm ∈ [-1, 1]
              ─► steer_norm = clip(steer_gain * x + steer_bias, -1, 1)
              ─► (optional) curvature-aware throttle scheduler
              ─► EMA + rate-limit smoothing  (matches mpc_jetracer)
              ─► publish /jetracer/cmd  (same interface as MPC -> driver)

The /cnnlstm/debug field order MIRRORS /mpc/debug from mpc_jetracer so
that the same analysis script can ingest either bag. See metrics_compare.py.
"""
from __future__ import absolute_import, division, print_function

import os
import sys
import time
import threading

import numpy as np
import rospy
from std_msgs.msg import Float32MultiArray, String
from sensor_msgs.msg import Image

# -- import our package (catkin_python_setup exposes src/cnn_lstm_jetracer) --
try:
    from cnn_lstm_jetracer.cfg import CNNLSTMParamsConfig
    from dynamic_reconfigure.server import Server
    _HAS_DYNRECONF = True
except Exception:
    CNNLSTMParamsConfig = None
    Server = None
    _HAS_DYNRECONF = False

from cnn_lstm_jetracer.utils import (
    imgmsg_to_cv2, preprocess_bgr_to_tensor,
    apex_to_cte_epsi, x_to_steer_norm, curvature_throttle,
)
from cnn_lstm_jetracer.metrics import DriveStats

# torch / torch2trt are deferred imports (heavy) -- inside _load_model
torch = None
build_model = None


# ============================================================================
#  defaults (mirrors CNNLSTMParams.cfg / default_cnnlstm.yaml)
# ============================================================================
P = {
    # Steering: road_following.ipynb -> car.steering = x*STEERING_GAIN + STEERING_BIAS
    # Condition 5 verified-good: STEERING_GAIN=1.5, STEERING_BIAS=0.
    'steer_gain':   1.50,
    'steer_bias':   0.00,
    'steer_invert': False,
    'steer_alpha':  0.55,
    'steer_rate':   0.20,

    # Throttle: road_following.ipynb uses a CONSTANT car.throttle = 0.15.
    # Default to that fixed value (mode 0) for a faithful reproduction; the
    # curvature schedule (mode 1) is optional and also in car.throttle units.
    'throttle_mode':   0,
    'fixed_throttle':  0.15,
    'v_max':           0.17,
    'v_min':           0.12,
    'steer_pen':       0.55,
    'cte_pen':         0.40,
    'thr_alpha':       0.35,
    'thr_rate':        0.03,

    'lookahead_m':     0.35,
    'lane_width_m':    0.30,

    'conf_min':        0.0,
    'frame_timeout_s': 0.5,
    'control_rate':    20.0,
}


# ============================================================================
#  smoothing helpers (independent for steer / throttle; mirrors MPC node)
# ============================================================================
class Smoother(object):
    def __init__(self, alpha=0.55, max_rate=0.20):
        self.alpha    = float(alpha)
        self.max_rate = float(max_rate)
        self.value    = 0.0
        self._init    = False

    def set_params(self, alpha=None, max_rate=None):
        if alpha    is not None: self.alpha    = float(alpha)
        if max_rate is not None: self.max_rate = float(max_rate)

    def reset(self):
        self.value = 0.0
        self._init = False

    def update(self, target):
        target = float(target)
        if not self._init:
            self.value = target
            self._init = True
            return self.value
        smoothed = self.alpha * target + (1.0 - self.alpha) * self.value
        delta = smoothed - self.value
        if delta > self.max_rate:
            smoothed = self.value + self.max_rate
        elif delta < -self.max_rate:
            smoothed = self.value - self.max_rate
        self.value = smoothed
        return smoothed


# ============================================================================
#  model wrapper — supports CNN, CNN-LSTM, and TensorRT
# ============================================================================
class ModelRunner(object):
    """Hides the difference between:
       * a plain ``CNNBackbone``  (single-shot inference)
       * a ``CNNLSTM``           (stateful step inference)
       * a TensorRT ``TRTModule`` (single-shot inference, fp16)
    """
    def __init__(self, model_type, ckpt_path, trt_path='', seq_len=5,
                 use_fp16=True, device='cuda'):
        global torch, build_model
        import torch as _torch                            # deferred import
        from cnn_lstm_jetracer.model import build_model as _bm
        torch = _torch
        build_model = _bm

        self.model_type = str(model_type).lower().strip()
        self.device     = device if torch.cuda.is_available() else 'cpu'
        self.use_fp16   = bool(use_fp16) and (self.device == 'cuda')
        self.seq_len    = int(seq_len)
        self._hidden    = None     # LSTM hidden state for stateful inference
        self._is_trt    = False
        self._model     = None

        if trt_path:
            try:
                from torch2trt import TRTModule
            except Exception as e:
                raise RuntimeError(
                    "torch2trt is required to load %r: %s" % (trt_path, e))
            m = TRTModule()
            m.load_state_dict(torch.load(trt_path))
            self._model  = m
            self._is_trt = True
            rospy.loginfo("[cnnlstm] loaded TensorRT model: %s", trt_path)
            return

        # build the PyTorch model and load the checkpoint (if any)
        self._model = build_model(model_type=self.model_type)
        self._model = self._model.to(self.device)
        if ckpt_path and os.path.isfile(ckpt_path):
            try:
                if self.model_type in ('cnn_lstm', 'cnnlstm', 'lstm'):
                    n, _ = self._model.load_resnet18_fc_checkpoint(
                        ckpt_path, strict=False)
                    rospy.loginfo("[cnnlstm] warm-started CNN-LSTM "
                                  "backbone with %d tensors from %s",
                                  n, ckpt_path)
                else:
                    sd = torch.load(ckpt_path, map_location='cpu')
                    # The reference repo saves the bare torchvision.resnet18
                    # state_dict; CNNBackbone wraps it in `.net`.
                    own = self._model.state_dict()
                    remapped = {}
                    for k, v in sd.items():
                        nk = k if k.startswith('net.') else 'net.' + k
                        if nk in own and own[nk].shape == v.shape:
                            remapped[nk] = v
                    own.update(remapped)
                    self._model.load_state_dict(own, strict=False)
                    rospy.loginfo("[cnnlstm] loaded %d/%d tensors from %s",
                                  len(remapped), len(own), ckpt_path)
            except Exception as e:
                rospy.logwarn("[cnnlstm] checkpoint load failed (%s); "
                              "using random init.", str(e))
        else:
            rospy.logwarn("[cnnlstm] no checkpoint at %r; using random init.",
                          ckpt_path)

        self._model.eval()
        if self.use_fp16:
            self._model = self._model.half()

    def reset_state(self):
        self._hidden = None

    def infer(self, bgr):
        """Returns (x_pred, y_pred, latency_ms)."""
        t0 = time.time()
        dtype = 'float16' if self.use_fp16 else 'float32'
        t = preprocess_bgr_to_tensor(bgr, device=self.device, dtype=dtype)
        with torch.no_grad():
            if self.model_type in ('cnn_lstm', 'cnnlstm', 'lstm') \
                    and not self._is_trt:
                if self._hidden is not None:
                    self._hidden = tuple(h.to(self.device) for h in self._hidden)
                y, self._hidden = self._model.step(t, self._hidden)
            else:
                y = self._model(t)
        y = y.detach().float().cpu().numpy().flatten()
        latency_ms = (time.time() - t0) * 1000.0
        x_pred = float(y[0]) if len(y) > 0 else 0.0
        y_pred = float(y[1]) if len(y) > 1 else 0.0
        return x_pred, y_pred, latency_ms


# ============================================================================
#  ROS node
# ============================================================================
class CNNLSTMNode(object):
    def __init__(self):
        rospy.init_node('cnnlstm_inference_node', anonymous=False)
        self._load_params()

        # publishers (created before model load so STOP is available early)
        self.pub_cmd     = rospy.Publisher('/jetracer/cmd',
                                           Float32MultiArray, queue_size=1)
        self.pub_debug   = rospy.Publisher('/cnnlstm/debug',
                                           Float32MultiArray, queue_size=1)
        self.pub_metrics = rospy.Publisher('/cnnlstm/metrics',
                                           String, queue_size=1)

        # ATTENTION: smoothers / runner MUST be created BEFORE we instantiate
        # dynamic_reconfigure.Server, because Server fires `_reconfigure` once
        # immediately on construction (level=~0) and the callback touches
        # `self.steer_sm` / `self.throttle_sm`. If we create the server first,
        # the very first callback call raises AttributeError and the node
        # dies in __init__ with exit code 1.
        self.steer_sm    = Smoother(alpha=P['steer_alpha'], max_rate=P['steer_rate'])
        self.throttle_sm = Smoother(alpha=P['thr_alpha'],   max_rate=P['thr_rate'])
        self.runner      = None     # set after model load below
        self.stats       = DriveStats(window=400, cte_threshold_m=0.05)
        self._last_frame_t = None

        # dynamic_reconfigure (optional). Safe to start now because the
        # smoothers above already exist.
        if _HAS_DYNRECONF and CNNLSTMParamsConfig is not None:
            Server(CNNLSTMParamsConfig, self._reconfigure)
            rospy.loginfo("[cnnlstm] dynamic_reconfigure ready.")
        else:
            rospy.loginfo("[cnnlstm] dynamic_reconfigure NOT available "
                          "(fall back to rosparam-only).")

        # model
        model_type = rospy.get_param('~model_type', 'cnn')
        model_path = rospy.get_param('~model_path', '')
        trt_path   = rospy.get_param('~model_trt_path', '')
        seq_len    = int(rospy.get_param('~seq_len', 5))
        use_fp16   = bool(rospy.get_param('~use_fp16', True))
        rospy.loginfo("[cnnlstm] model_type=%s  ckpt=%s  trt=%s  fp16=%s",
                      model_type, model_path or '<none>',
                      trt_path or '<none>', use_fp16)
        self.runner = ModelRunner(
            model_type=model_type, ckpt_path=model_path, trt_path=trt_path,
            seq_len=seq_len, use_fp16=use_fp16)

        # publish STOP on shutdown
        rospy.on_shutdown(self._on_shutdown)

        image_in = rospy.get_param('~image_in', '/csi_cam_0/image_raw')
        rospy.Subscriber(image_in, Image, self._image_cb, queue_size=1,
                         buff_size=2 ** 24)

        # watchdog (frame timeout STOP)
        rospy.Timer(rospy.Duration(0.1), self._watchdog)
        # 1 Hz metrics log
        rospy.Timer(rospy.Duration(1.0), self._log_metrics)

        rospy.loginfo("[cnnlstm] ready, subscribing %s ...", image_in)

    # ---- param helpers --------------------------------------------------
    def _load_params(self):
        for k, default in list(P.items()):
            try:
                P[k] = type(default)(rospy.get_param('~' + k, default))
            except Exception:
                P[k] = default

    def _reconfigure(self, config, level):
        for k in list(P.keys()):
            if hasattr(config, k):
                P[k] = getattr(config, k)
        # apply to smoothers (defensive: Server may invoke this very early)
        sm = getattr(self, 'steer_sm', None)
        if sm is not None:
            sm.set_params(alpha=P['steer_alpha'], max_rate=P['steer_rate'])
        sm = getattr(self, 'throttle_sm', None)
        if sm is not None:
            sm.set_params(alpha=P['thr_alpha'], max_rate=P['thr_rate'])
        rospy.loginfo_throttle(2.0,
            "[cnnlstm] gain=%.2f bias=%+.2f invert=%s thr_mode=%d "
            "fixed=%.2f vmin=%.2f vmax=%.2f look=%.2f lw=%.2f",
            P['steer_gain'], P['steer_bias'], P['steer_invert'],
            int(P['throttle_mode']), P['fixed_throttle'],
            P['v_min'], P['v_max'], P['lookahead_m'], P['lane_width_m'])
        return config

    # ---- image callback (one inference per frame) ----------------------
    def _image_cb(self, msg):
        try:
            bgr = imgmsg_to_cv2(msg)
        except Exception as e:
            rospy.logwarn_throttle(2.0, "[cnnlstm] image decode failed: %s",
                                   str(e))
            return
        self._last_frame_t = rospy.Time.now()

        try:
            x_pred, _y_pred, latency_ms = self.runner.infer(bgr)
        except Exception as e:
            rospy.logerr_throttle(2.0, "[cnnlstm] inference failed: %s",
                                  str(e))
            self._publish_cmd(0.0, 0.0)
            return

        # confidence = |x_pred| relative to expected range
        conf = float(np.clip(abs(x_pred), 0.0, 1.0))
        if conf < float(P['conf_min']):
            # treat as no-confidence frame -> coast
            self.throttle_sm.update(0.0)
            self._publish_cmd(0.0, self.throttle_sm.value)
            self._publish_debug(0.0, self.throttle_sm.value, 0.0, 0.0,
                                x_pred, latency_ms, self.stats.fps.fps(),
                                conf)
            return

        # steering
        steer_target = x_to_steer_norm(
            x_pred,
            steer_gain=P['steer_gain'], steer_bias=P['steer_bias'],
            invert=bool(P['steer_invert']))
        steer_norm = self.steer_sm.update(steer_target)

        # convert x into a cte_m / epsi_rad indicator (for metrics & log)
        cte_est, epsi_est = apex_to_cte_epsi(
            x_pred, _y_pred,
            lane_width_m=P['lane_width_m'],
            lookahead_m=P['lookahead_m'])

        # throttle
        if int(P['throttle_mode']) == 0:
            thr_target = float(P['fixed_throttle'])
        else:
            thr_target = curvature_throttle(
                steer_norm=steer_norm, cte_est=cte_est, lane_curv=0.0,
                v_max=P['v_max'], v_min=P['v_min'],
                steer_pen=P['steer_pen'], cte_pen=P['cte_pen'],
                curv_pen=0.0, max_steer=1.0)
        throttle = self.throttle_sm.update(thr_target)

        self._publish_cmd(steer_norm, throttle)
        fps = self.stats.fps.fps()
        self._publish_debug(steer_norm, throttle, cte_est, epsi_est,
                            x_pred, latency_ms, fps, conf)

        # update running stats for comparison report
        self.stats.update(
            latency_ms=latency_ms, cte_m=cte_est, epsi_rad=epsi_est,
            steer_norm=steer_norm, throttle=throttle, stopped=False)

        rospy.loginfo_throttle(0.5,
            "[cnnlstm] x=%+.2f -> steer=%+.2f thr=%.2f | cte=%+.3fm "
            "epsi=%+.2frad lat=%.1fms fps=%.1f",
            x_pred, steer_norm, throttle, cte_est, epsi_est,
            latency_ms, fps)

    # ---- watchdog -------------------------------------------------------
    def _watchdog(self, event):
        if self._last_frame_t is None:
            return
        elapsed = (rospy.Time.now() - self._last_frame_t).to_sec()
        if elapsed > float(P['frame_timeout_s']):
            rospy.logwarn_throttle(2.0,
                "[cnnlstm] no /image for %.2fs -> STOP", elapsed)
            self._publish_cmd(0.0, 0.0)
            self.steer_sm.reset()
            self.throttle_sm.reset()
            self.runner.reset_state()
            self.stats.stop_events += 1

    # ---- metrics log ----------------------------------------------------
    def _log_metrics(self, event):
        snap = self.stats.snapshot()
        msg = String()
        msg.data = (
            "samples=%d lat_mean_ms=%.2f lat_max_ms=%.2f "
            "cte_rms_m=%.4f cte_max_m=%.4f cte_breach=%.3f "
            "epsi_rms_rad=%.4f steer_jerk_rms=%.3f "
            "fps=%.2f stop_events=%d") % (
                snap['samples'],
                snap['latency_ms_mean'], snap['latency_ms_max'],
                snap['cte_m_rms'], snap['cte_m_max'],
                snap['cte_breach_ratio'],
                snap['epsi_rad_rms'], snap['steer_jerk_rms'],
                snap['fps'], snap['stop_events'])
        self.pub_metrics.publish(msg)

    # ---- publishers -----------------------------------------------------
    def _publish_cmd(self, steer_norm, throttle_norm):
        msg = Float32MultiArray()
        msg.data = [float(steer_norm), float(throttle_norm)]
        self.pub_cmd.publish(msg)

    def _publish_debug(self, steer_norm, throttle, cte_est, epsi_est,
                       raw_x, latency_ms, fps, conf):
        d = Float32MultiArray()
        d.data = [float(steer_norm), float(throttle),
                  float(cte_est), float(epsi_est),
                  float(raw_x), float(latency_ms),
                  float(fps), float(conf)]
        self.pub_debug.publish(d)

    def _on_shutdown(self):
        rospy.loginfo("[cnnlstm] shutdown -> STOP")
        try:
            self._publish_cmd(0.0, 0.0)
        except Exception:
            pass

    def spin(self):
        rospy.spin()


def main():
    try:
        CNNLSTMNode().spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
