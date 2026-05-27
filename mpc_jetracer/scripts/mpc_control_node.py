#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mpc_control_node.py  (rebuild v0.2.0)

Subscribes  /lane/info       [cte_m, epsi_rad, detected, lane_curv]
Publishes   /jetracer/cmd    [steer_norm (-1..1), throttle_norm (0..1)]
            /mpc/debug       [steer_norm, throttle, cte, epsi,
                              steer_rad, latency_ms, iters, lane_curv]

Pipeline
--------
  /lane/info ─► LateralMPC.solve(cte, epsi, v_mpc_ms)  →  steer_rad
              ─► CurvatureThrottle.update(steer, cte, curv)  →  thr ∈ [0,1]
              ─► EMA + rate-limit  →  thr smoothed
              ─► steer_rad → steer_norm = clip(steer/max_steer, -1, 1)
              ─► publish /jetracer/cmd  (driver maps to PWM with deadband)

  Watchdog timer publishes STOP if /lane/info goes silent.
  Lost-lane counter publishes STOP after `lost_limit` consecutive frames.
"""

import rospy
import numpy as np
from std_msgs.msg import Float32MultiArray
from dynamic_reconfigure.server import Server
from mpc_jetracer.cfg import MPCParamsConfig

from mpc_jetracer.mpc_solver import LateralMPC, CurvatureThrottle


# ============================================================================
#  defaults  (mirrors MPCParams.cfg)
# ============================================================================
mpc_params = {
    # MPC solver
    'horizon':    8,
    'dt':         0.10,
    'Q_cte':      25.0,
    'Q_epsi':     12.0,
    'R_steer':    1.5,
    'R_dsteer':   20.0,
    'Qf_cte':     50.0,
    'Qf_epsi':    25.0,
    'max_iter':   25,
    'ftol':       1e-4,
    # Vehicle
    'wheelbase':  0.165,          # MEASURE YOURS (axle-to-axle). dominant param.
    'max_steer':  0.52,           # physical full-lock road-wheel angle [rad]
    'v_mpc_ms':   1.20,           # PHYSICAL speed used by dynamics
    # Throttle scheduler (output is in car.throttle units; cruise ~0.15)
    'v_max':      0.17,
    'v_min':      0.12,
    'steer_pen':  0.55,
    'cte_pen':    0.40,
    'curv_pen':   0.40,
    'thr_alpha':  0.35,
    'thr_rate':   0.03,
    # Safety
    'lost_limit':    25,
    'steer_invert':  False,
    'control_rate':  20.0,
}


# ============================================================================
#  throttle smoother (EMA + rate limit)
# ============================================================================
class ThrottleSmoother(object):
    def __init__(self, alpha=0.35, max_rate=0.06):
        self.alpha    = float(alpha)
        self.max_rate = float(max_rate)
        self.value    = 0.0

    def set_params(self, alpha=None, max_rate=None):
        if alpha    is not None: self.alpha    = float(alpha)
        if max_rate is not None: self.max_rate = float(max_rate)

    def reset(self):
        self.value = 0.0

    def update(self, target):
        target = float(target)
        smoothed = self.alpha * target + (1.0 - self.alpha) * self.value
        delta = smoothed - self.value
        if delta > self.max_rate:
            smoothed = self.value + self.max_rate
        elif delta < -self.max_rate:
            smoothed = self.value - self.max_rate
        self.value = smoothed
        return smoothed


# ============================================================================
#  globals
# ============================================================================
solver         = None
throttle_ctrl  = None
thr_smoother   = ThrottleSmoother()
pub_cmd        = None
pub_debug      = None
lost_count     = 0
_last_lane_msg_t = None


# ============================================================================
#  dynamic_reconfigure
# ============================================================================
def reconfigure_callback(config, level):
    global mpc_params, solver, throttle_ctrl, thr_smoother
    for k in list(mpc_params.keys()):
        if hasattr(config, k):
            mpc_params[k] = getattr(config, k)

    if solver is not None:
        solver.set_params(
            horizon=int(mpc_params['horizon']),
            dt=float(mpc_params['dt']),
            wheelbase=float(mpc_params['wheelbase']),
            max_steer=float(mpc_params['max_steer']),
            Q_cte=float(mpc_params['Q_cte']),
            Q_epsi=float(mpc_params['Q_epsi']),
            R_steer=float(mpc_params['R_steer']),
            R_dsteer=float(mpc_params['R_dsteer']),
            Qf_cte=float(mpc_params['Qf_cte']),
            Qf_epsi=float(mpc_params['Qf_epsi']),
            max_iter=int(mpc_params['max_iter']),
            ftol=float(mpc_params['ftol']),
        )
    if throttle_ctrl is not None:
        throttle_ctrl.set_params(
            v_max=float(mpc_params['v_max']),
            v_min=float(mpc_params['v_min']),
            steer_pen=float(mpc_params['steer_pen']),
            cte_pen=float(mpc_params['cte_pen']),
            curv_pen=float(mpc_params['curv_pen']),
        )
    thr_smoother.set_params(
        alpha=float(mpc_params['thr_alpha']),
        max_rate=float(mpc_params['thr_rate']),
    )

    rospy.loginfo_throttle(2.0,
        "[mpc] N=%d dt=%.2f Q(cte/epsi)=%.1f/%.1f R(s/ds)=%.1f/%.1f "
        "v_phy=%.2fm/s v(min/max)=%.2f/%.2f invert=%s",
        mpc_params['horizon'], mpc_params['dt'],
        mpc_params['Q_cte'], mpc_params['Q_epsi'],
        mpc_params['R_steer'], mpc_params['R_dsteer'],
        mpc_params['v_mpc_ms'],
        mpc_params['v_min'], mpc_params['v_max'],
        mpc_params['steer_invert'])
    return config


# ============================================================================
#  helpers
# ============================================================================
def steer_rad_to_jetracer(steer_rad, max_steer_rad, invert=False):
    s = float(steer_rad) / max(float(max_steer_rad), 1e-6)
    if invert:
        s = -s
    return float(np.clip(s, -1.0, 1.0))


def _publish_cmd(steer_norm, throttle_norm):
    if pub_cmd is None:
        return
    msg = Float32MultiArray()
    msg.data = [float(steer_norm), float(throttle_norm)]
    pub_cmd.publish(msg)


# ============================================================================
#  /lane/info callback (one MPC step per lane msg)
# ============================================================================
def lane_callback(msg):
    global solver, throttle_ctrl, lost_count, _last_lane_msg_t

    if len(msg.data) < 3:
        return

    cte      = float(msg.data[0])
    epsi     = float(msg.data[1])
    detected = bool(msg.data[2] > 0.5)
    lane_curv = float(msg.data[3]) if len(msg.data) > 3 else 0.0

    _last_lane_msg_t = rospy.Time.now()

    # ---- lane lost: ramp down and STOP after lost_limit frames -----------
    if not detected:
        lost_count += 1
        if lost_count > int(mpc_params['lost_limit']):
            rospy.logwarn_throttle(2.0,
                "[mpc] lane lost > %d frames -> STOP",
                int(mpc_params['lost_limit']))
            _publish_cmd(0.0, 0.0)
            thr_smoother.reset()
            solver.reset()
            return
        # in lost-grace window, slowly decay throttle (don't latch full speed)
        throttle = thr_smoother.update(0.0)
        _publish_cmd(0.0, throttle)
        return
    lost_count = 0

    # ---- MPC solve -------------------------------------------------------
    v_mpc = float(mpc_params['v_mpc_ms'])

    t0 = rospy.Time.now()
    steer_rad, info = solver.solve(cte, epsi, v_mpc)
    elapsed_ms = (rospy.Time.now() - t0).to_sec() * 1000.0

    # ---- throttle: curvature schedule + smoother -------------------------
    thr_target = throttle_ctrl.update(
        steer_cmd=steer_rad, cte=cte, lane_curv=lane_curv,
        max_steer=float(mpc_params['max_steer']),
    )
    throttle = thr_smoother.update(thr_target)

    # ---- publish ---------------------------------------------------------
    steer_norm = steer_rad_to_jetracer(
        steer_rad,
        float(mpc_params['max_steer']),
        invert=bool(mpc_params['steer_invert']),
    )
    _publish_cmd(steer_norm, throttle)

    if pub_debug is not None:
        d = Float32MultiArray()
        d.data = [
            float(steer_norm), float(throttle),
            float(cte), float(epsi),
            float(steer_rad), float(elapsed_ms),
            float(info.get('iters', 0)),
            float(lane_curv),
        ]
        pub_debug.publish(d)

    rospy.loginfo_throttle(0.5,
        "[mpc] cte=%+.3fm epsi=%+.3frad curv=%+.2f -> "
        "steer=%+.2f(%+.3frad) thr=%.2f (tgt %.2f) | %.1fms iter=%d%s",
        cte, epsi, lane_curv, steer_norm, steer_rad, throttle, thr_target,
        elapsed_ms, int(info.get('iters', 0)),
        ' [FB]' if info.get('fallback') else '')


# ============================================================================
#  watchdog — publish STOP if /lane/info goes silent
# ============================================================================
def watchdog_timer(event):
    global _last_lane_msg_t
    if _last_lane_msg_t is None:
        return
    elapsed = (rospy.Time.now() - _last_lane_msg_t).to_sec()
    if elapsed > 0.5:
        rospy.logwarn_throttle(2.0,
            "[mpc] no /lane/info for %.2fs -> STOP", elapsed)
        _publish_cmd(0.0, 0.0)
        thr_smoother.reset()


def main():
    global solver, throttle_ctrl, pub_cmd, pub_debug

    rospy.init_node('mpc_control_node', anonymous=False)

    solver = LateralMPC(
        horizon=int(mpc_params['horizon']),
        dt=float(mpc_params['dt']),
        wheelbase=float(mpc_params['wheelbase']),
        max_steer=float(mpc_params['max_steer']),
        Q_cte=float(mpc_params['Q_cte']),
        Q_epsi=float(mpc_params['Q_epsi']),
        R_steer=float(mpc_params['R_steer']),
        R_dsteer=float(mpc_params['R_dsteer']),
        Qf_cte=float(mpc_params['Qf_cte']),
        Qf_epsi=float(mpc_params['Qf_epsi']),
        max_iter=int(mpc_params['max_iter']),
        ftol=float(mpc_params['ftol']),
    )
    throttle_ctrl = CurvatureThrottle(
        v_max=float(mpc_params['v_max']),
        v_min=float(mpc_params['v_min']),
        steer_pen=float(mpc_params['steer_pen']),
        cte_pen=float(mpc_params['cte_pen']),
        curv_pen=float(mpc_params['curv_pen']),
    )
    thr_smoother.set_params(
        alpha=float(mpc_params['thr_alpha']),
        max_rate=float(mpc_params['thr_rate']),
    )

    Server(MPCParamsConfig, reconfigure_callback)

    pub_cmd   = rospy.Publisher('/jetracer/cmd', Float32MultiArray, queue_size=1)
    pub_debug = rospy.Publisher('/mpc/debug',    Float32MultiArray, queue_size=1)

    rospy.Subscriber('/lane/info', Float32MultiArray, lane_callback,
                     queue_size=1)

    rospy.Timer(rospy.Duration(0.1), watchdog_timer)

    def _on_shutdown():
        rospy.loginfo("[mpc] shutdown -> STOP cmd")
        _publish_cmd(0.0, 0.0)

    rospy.on_shutdown(_on_shutdown)
    rospy.loginfo("[mpc] ready, waiting for /lane/info ...")
    rospy.spin()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
