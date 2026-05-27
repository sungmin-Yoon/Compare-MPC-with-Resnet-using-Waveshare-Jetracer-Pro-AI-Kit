#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
metrics_observer_node.py — unified, controller-agnostic driving-performance
observer for the MPC vs CNN(ResNet) comparison (project plan §11–§14).

Why this node exists
--------------------
Before this node, MPC logged the CTE from *its own* lane detector while the
CNN logged a CTE *estimated from its own network output*. Those two numbers
live on different rulers, so comparing them is circular and unfair.

This observer fixes that. It measures BOTH controllers with the SAME
independent ruler: the classic-CV lane detector's ``/lane/info``. You run
``lane_detection_node`` as a *passive observer* alongside whichever controller
is driving (for MPC it is already running; for the CNN you launch it
read-only — it does NOT publish /jetracer/cmd), and this node records the
same ground-truth CTE / EPSI / curvature / lane-loss signal for each run.

It is intentionally SELF-CONTAINED: it imports only rospy + std_msgs (no cv2,
no torch, no package src), so the identical file lives in both packages and
runs the same way regardless of which controller is under test.

Inputs
------
  ~lane_info  (/lane/info)      Float32MultiArray [cte_m, epsi_rad,
                                detected(0/1), lane_curv]   <- GROUND TRUTH
  ~cmd        (/jetracer/cmd)   Float32MultiArray [steer_norm, throttle]
  ~mpc_debug  (/mpc/debug)      Float32MultiArray [..,..,..,.., .., latency_ms,..]
  ~cnn_debug  (/cnnlstm/debug)  Float32MultiArray [..,..,..,.., .., latency_ms,..]
  ~lap_topic  (/jetracer/lap)   std_msgs/Bool | std_msgs/Empty  (optional)

The controller debug topics are used ONLY for the latency field (index 5);
CTE/EPSI for scoring always come from /lane/info so the two controllers are
scored identically.

Outputs
-------
  ~summary_topic (/metrics/summary)  std_msgs/String   live snapshot @ print_period
  CSV  <csv_dir>/<controller>_<timestamp>.csv          one row per /lane/info
  TXT  <same>.summary.txt                              final KPI report (on exit)

KPI set (aligned with the proposal)
-----------------------------------
  * CTE       : RMS, MAX, % within ±5 cm, % breach          (target ≤ 5 cm)
  * EPSI      : RMS, MAX (heading error)
  * latency   : mean, max, p95                              (target ≤ 30 ms)
  * steer jerk: RMS of d(steer_norm)/dt                     (smoothness)
  * throttle  : mean, std                                   (speed consistency)
  * FPS       : command publish rate
  * robustness: lane-loss events, recoveries, recovery rate,
                longest loss [s], total lost [s]
  * lap time  : count / mean / min / max (if lap markers are published)
  * run time  : wall-clock duration of the logged run
"""
from __future__ import absolute_import, division, print_function

import os
import csv
import math
import time
from collections import deque

import rospy
from std_msgs.msg import Float32MultiArray, String, Bool, Empty


# ---------------------------------------------------------------------------
#  tiny self-contained streaming accumulator
# ---------------------------------------------------------------------------
class Accum(object):
    """Streaming mean / RMS / max / std / threshold ratios over the WHOLE run,
    plus an optional sample list (for exact percentiles, e.g. latency p95)."""

    def __init__(self, keep_samples=False):
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.absmax = 0.0
        self.n_above = 0          # |x| > thr (set thr via push)
        self.keep = bool(keep_samples)
        self.samples = [] if keep_samples else None

    def push(self, v, thr=None):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return
        self.n += 1
        self.sum += v
        self.sumsq += v * v
        if abs(v) > self.absmax:
            self.absmax = abs(v)
        if thr is not None and abs(v) > thr:
            self.n_above += 1
        if self.keep:
            self.samples.append(v)

    def mean(self):
        return self.sum / self.n if self.n else 0.0

    def rms(self):
        return math.sqrt(self.sumsq / self.n) if self.n else 0.0

    def std(self):
        if not self.n:
            return 0.0
        m = self.mean()
        var = max(0.0, self.sumsq / self.n - m * m)
        return math.sqrt(var)

    def max(self):
        return self.absmax

    def ratio_above(self):
        return self.n_above / float(self.n) if self.n else 0.0

    def ratio_within(self):
        return 1.0 - self.ratio_above() if self.n else 0.0

    def percentile(self, q):
        if not self.keep or not self.samples:
            return 0.0
        data = sorted(self.samples)
        if len(data) == 1:
            return data[0]
        q = max(0.0, min(100.0, float(q)))
        idx = (len(data) - 1) * q / 100.0
        lo = int(math.floor(idx)); hi = int(math.ceil(idx))
        if lo == hi:
            return data[lo]
        f = idx - lo
        return data[lo] * (1.0 - f) + data[hi] * f


class Rolling(object):
    """Small fixed window used only for the live console print."""
    def __init__(self, n=200):
        self.buf = deque(maxlen=int(n))

    def push(self, v):
        try:
            self.buf.append(float(v))
        except (TypeError, ValueError):
            pass

    def rms(self):
        if not self.buf:
            return 0.0
        return math.sqrt(sum(x * x for x in self.buf) / len(self.buf))

    def mean(self):
        return sum(self.buf) / len(self.buf) if self.buf else 0.0


# ---------------------------------------------------------------------------
#  observer
# ---------------------------------------------------------------------------
class MetricsObserver(object):
    def __init__(self):
        rospy.init_node('metrics_observer_node', anonymous=False)

        self.controller = str(rospy.get_param('~controller', 'auto')).lower()
        self.cte_thr    = float(rospy.get_param('~cte_threshold_m', 0.05))
        self.lat_target = float(rospy.get_param('~latency_target_ms', 30.0))
        self.print_dt   = float(rospy.get_param('~print_period', 2.0))
        self.recover_n  = int(rospy.get_param('~recover_frames', 3))
        # a loss that persists longer than this counts as an unrecovered failure
        self.fail_loss_s = float(rospy.get_param('~fail_loss_s', 2.0))

        lane_topic = rospy.get_param('~lane_info', '/lane/info')
        cmd_topic  = rospy.get_param('~cmd',       '/jetracer/cmd')
        mpc_dbg    = rospy.get_param('~mpc_debug', '/mpc/debug')
        cnn_dbg    = rospy.get_param('~cnn_debug', '/cnnlstm/debug')
        lap_topic  = rospy.get_param('~lap_topic', '/jetracer/lap')

        csv_dir = os.path.expanduser(
            rospy.get_param('~csv_dir', '~/jetracer_metrics'))
        os.makedirs(csv_dir, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        name  = rospy.get_param('~csv', '') or \
            ('%s_%s.csv' % (self.controller, stamp))
        self.csv_path = os.path.join(csv_dir, name)
        self.txt_path = self.csv_path.rsplit('.', 1)[0] + '.summary.txt'

        # ---- full-run accumulators (authoritative report) ----
        self.cte   = Accum()
        self.epsi  = Accum()
        self.curv  = Accum()
        self.steer = Accum()
        self.thr   = Accum()
        self.jerk  = Accum()
        self.lat   = Accum(keep_samples=True)

        # ---- rolling (live print only) ----
        self.cte_live  = Rolling(200)
        self.jerk_live = Rolling(200)

        # ---- state ----
        self._t0          = None
        self._last_cmd    = (0.0, 0.0)     # steer, throttle
        self._last_lat    = float('nan')
        self._jerk_v      = None
        self._jerk_t      = None
        self._cur_jerk    = 0.0
        self._cmd_times   = deque(maxlen=60)

        # lane-loss tracking
        self._lost          = False
        self._loss_start    = None
        self._loss_events   = 0
        self._recoveries    = 0
        self._recover_run   = 0
        self._total_lost_s  = 0.0
        self._longest_loss  = 0.0
        self._unrecovered   = False

        # laps
        self._laps        = []
        self._last_lap_t  = None

        self._rows = []
        self._pending_event = ''

        # ---- subscriptions ----
        rospy.Subscriber(cmd_topic,  Float32MultiArray, self._cmd_cb,
                         queue_size=20)
        rospy.Subscriber(lane_topic, Float32MultiArray, self._lane_cb,
                         queue_size=20)
        if self.controller in ('mpc', 'auto'):
            rospy.Subscriber(mpc_dbg, Float32MultiArray,
                             lambda m: self._dbg_cb(m, 'mpc'), queue_size=20)
        if self.controller in ('cnn', 'auto'):
            rospy.Subscriber(cnn_dbg, Float32MultiArray,
                             lambda m: self._dbg_cb(m, 'cnn'), queue_size=20)
        rospy.Subscriber(lap_topic, Bool,  self._lap_cb, queue_size=10)
        rospy.Subscriber(lap_topic, Empty, lambda m: self._lap_mark(),
                         queue_size=10)

        self.pub_summary = rospy.Publisher(
            rospy.get_param('~summary_topic', '/metrics/summary'),
            String, queue_size=1)

        self._csv_f = open(self.csv_path, 'w')
        self._csv_w = csv.writer(self._csv_f)
        self._csv_w.writerow([
            't_rel', 'controller', 'cte_m', 'epsi_rad', 'detected',
            'lane_curv', 'steer_norm', 'throttle', 'steer_jerk_s',
            'latency_ms', 'lane_lost', 'event'])
        self._csv_f.flush()

        rospy.on_shutdown(self._finalize)
        rospy.Timer(rospy.Duration(self.print_dt), self._print_cb)

        rospy.loginfo("[metrics] observer ready (controller=%s)",
                      self.controller)
        rospy.loginfo("[metrics] ruler=%s cmd=%s -> CSV %s",
                      lane_topic, cmd_topic, self.csv_path)
        rospy.loginfo("[metrics] CTE/EPSI scored from the INDEPENDENT CV "
                      "ruler for BOTH controllers (run lane_detection_node "
                      "passively next to the CNN).")

    # ---- callbacks ---------------------------------------------------------
    def _now(self):
        return rospy.Time.now().to_sec()

    def _cmd_cb(self, msg):
        d = list(msg.data)
        steer = d[0] if len(d) > 0 else 0.0
        throt = d[1] if len(d) > 1 else 0.0
        self._last_cmd = (steer, throt)
        t = self._now()
        self._cmd_times.append(t)
        # steering jerk from the command stream (wall clock)
        if self._jerk_v is not None and self._jerk_t is not None:
            dt = max(t - self._jerk_t, 1e-3)
            self._cur_jerk = (steer - self._jerk_v) / dt
            self.jerk.push(self._cur_jerk)
            self.jerk_live.push(self._cur_jerk)
        self._jerk_v, self._jerk_t = steer, t

    def _dbg_cb(self, msg, which):
        d = list(msg.data)
        if len(d) > 5:
            self._last_lat = float(d[5])
        if self.controller == 'auto':
            self.controller = which   # latch to first controller that talks

    def _lap_cb(self, msg):
        if bool(msg.data):
            self._lap_mark()

    def _lap_mark(self):
        t = self._now()
        if self._last_lap_t is not None:
            self._laps.append(t - self._last_lap_t)
            self._pending_event = 'LAP'
            rospy.loginfo("[metrics] lap %d: %.2f s",
                          len(self._laps), self._laps[-1])
        self._last_lap_t = t

    def _lane_cb(self, msg):
        """Authoritative scoring tick: one CSV row per ground-truth sample."""
        d = list(msg.data)
        if len(d) < 4:
            return
        cte_m, epsi, detected, curv = d[0], d[1], d[2], d[3]
        t = self._now()
        if self._t0 is None:
            self._t0 = t
        t_rel = t - self._t0
        is_det = detected >= 0.5

        event = self._pending_event
        self._pending_event = ''

        # ---- lane-loss state machine ----
        if not is_det and not self._lost:
            self._lost = True
            self._loss_start = t
            self._loss_events += 1
            self._recover_run = 0
            event = event or 'LOSS'
        elif is_det and self._lost:
            self._recover_run += 1
            if self._recover_run >= self.recover_n:
                dur = t - (self._loss_start or t)
                self._total_lost_s += dur
                self._longest_loss = max(self._longest_loss, dur)
                if dur > self.fail_loss_s:
                    self._unrecovered = True
                else:
                    self._recoveries += 1
                self._lost = False
                self._loss_start = None
                event = event or 'RECOVER'
        elif is_det:
            self._recover_run = 0

        # ---- score only while the lane is actually detected ----
        if is_det:
            self.cte.push(cte_m, thr=self.cte_thr)
            self.epsi.push(epsi)
            self.curv.push(curv)
            self.cte_live.push(cte_m)
        steer, throt = self._last_cmd
        self.steer.push(steer)
        self.thr.push(throt)
        if not math.isnan(self._last_lat):
            self.lat.push(self._last_lat)

        self._csv_w.writerow([
            '%.4f' % t_rel, self.controller,
            '%.5f' % cte_m, '%.5f' % epsi, int(is_det), '%.5f' % curv,
            '%.4f' % steer, '%.4f' % throt, '%.3f' % self._cur_jerk,
            ('%.3f' % self._last_lat) if not math.isnan(self._last_lat)
            else '', int(self._lost), event])
        # flush sparingly
        if self.cte.n % 30 == 0:
            self._csv_f.flush()

    # ---- live reporting ----------------------------------------------------
    def _cmd_fps(self):
        if len(self._cmd_times) < 2:
            return 0.0
        dt = self._cmd_times[-1] - self._cmd_times[0]
        return (len(self._cmd_times) - 1) / dt if dt > 0 else 0.0

    def _print_cb(self, _evt):
        if self.cte.n == 0:
            return
        s = ("[%s] n=%d  cte_rms=%.3fm cte_max=%.3fm (in±%dcm %.0f%%)  "
             "epsi_rms=%.3f  lat=%.1f/%.1fms p95=%.1f  jerk=%.2f/s  "
             "fps=%.1f  loss=%d/rec=%d") % (
            self.controller, self.cte.n,
            self.cte_live.rms(), self.cte.max(),
            int(self.cte_thr * 100), 100.0 * self.cte.ratio_within(),
            self.epsi.rms(),
            self.lat.mean(), self.lat.max(), self.lat.percentile(95),
            self.jerk_live.rms(), self._cmd_fps(),
            self._loss_events, self._recoveries)
        rospy.loginfo_throttle(self.print_dt, "%s", s)
        try:
            self.pub_summary.publish(String(data=s))
        except Exception:
            pass

    # ---- final report ------------------------------------------------------
    def _finalize(self):
        try:
            self._csv_f.flush(); self._csv_f.close()
        except Exception:
            pass

        run_s = (self._now() - self._t0) if self._t0 else 0.0
        rec_rate = (self._recoveries / float(self._loss_events)
                    if self._loss_events else 1.0)
        lat_ok = self.lat.percentile(95) <= self.lat_target if self.lat.n else False
        cte_ok = self.cte.ratio_within() >= 0.95 if self.cte.n else False
        success = (not self._unrecovered)

        lap_line = "laps: none"
        if self._laps:
            lap_line = ("laps: n=%d mean=%.2fs min=%.2fs max=%.2fs" % (
                len(self._laps), sum(self._laps) / len(self._laps),
                min(self._laps), max(self._laps)))

        lines = [
            "=" * 64,
            " DRIVING-PERFORMANCE REPORT  (controller=%s)" % self.controller,
            " ruler = independent classic-CV /lane/info  (same for MPC & CNN)",
            "=" * 64,
            " samples (scored)     : %d" % self.cte.n,
            " run time             : %.1f s" % run_s,
            "",
            " CTE  [cross-track error to lane center]",
            "   RMS                : %.4f m" % self.cte.rms(),
            "   MAX                : %.4f m" % self.cte.max(),
            "   within ±%-4.0fcm     : %.1f %%   %s" % (
                self.cte_thr * 100, 100.0 * self.cte.ratio_within(),
                "(PASS)" if cte_ok else "(check)"),
            "   breach (>±%-3.0fcm)  : %.1f %%" % (
                self.cte_thr * 100, 100.0 * self.cte.ratio_above()),
            "",
            " EPSI [heading error to lane tangent]",
            "   RMS                : %.4f rad" % self.epsi.rms(),
            "   MAX                : %.4f rad" % self.epsi.max(),
            "",
            " LATENCY [control loop]",
            "   mean               : %.2f ms" % self.lat.mean(),
            "   max                : %.2f ms" % self.lat.max(),
            "   p95                : %.2f ms   %s (target ≤ %.0f ms)" % (
                self.lat.percentile(95),
                "(PASS)" if lat_ok else "(check)", self.lat_target),
            "",
            " SMOOTHNESS / SPEED",
            "   steer jerk RMS     : %.3f /s" % self.jerk.rms(),
            "   steer mean|max     : %.3f | %.3f" % (
                self.steer.mean(), self.steer.max()),
            "   throttle mean      : %.4f (car.throttle units)" % self.thr.mean(),
            "   throttle std       : %.4f  (speed consistency)" % self.thr.std(),
            "   cmd rate (fps)     : %.1f" % self._cmd_fps(),
            "",
            " ROBUSTNESS",
            "   lane-loss events   : %d" % self._loss_events,
            "   recoveries         : %d  (rate %.0f%%)" % (
                self._recoveries, 100.0 * rec_rate),
            "   longest loss       : %.2f s" % self._longest_loss,
            "   total lost time    : %.2f s" % self._total_lost_s,
            "   run success        : %s" % ("YES" if success else
                                            "NO (unrecovered loss)"),
            "   " + lap_line,
            "=" * 64,
            " CSV: %s" % self.csv_path,
        ]
        report = "\n".join(lines)
        try:
            with open(self.txt_path, 'w') as f:
                f.write(report + "\n")
        except Exception as e:
            rospy.logwarn("[metrics] could not write summary: %s", str(e))
        rospy.loginfo("\n%s", report)
        rospy.loginfo("[metrics] summary -> %s", self.txt_path)


def main():
    try:
        MetricsObserver()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
