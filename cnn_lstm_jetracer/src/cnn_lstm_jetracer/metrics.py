# -*- coding: utf-8 -*-
"""
metrics.py — running metrics that match the MPC comparison spec.

The mpc_jetracer ``/mpc/debug`` topic carries
    [steer_norm, throttle, cte, epsi, steer_rad, latency_ms, iters, lane_curv]

We publish ``/cnnlstm/debug`` with the SAME field order so that the analysis
script (``metrics_compare.py``) can ingest either bag with the same parser:
    [steer_norm, throttle, cte_est, epsi_est, raw_x, latency_ms, fps, conf]

Quantitative comparison indicators (cf. project plan §6/§7):

* **latency_ms** — inference time (target ≤ 30 ms).
* **cte_est**   — estimated lateral error to lane center [m]
                  (RMS · MAX · ratio of |cte| > 5cm).
* **epsi_est**  — estimated heading error to lane tangent [rad].
* **steer_jerk** — d(steer_norm)/dt; quantifies wobble.
* **fps**       — actual update rate at the inference node.
* **stop_events** — how many times the controller commanded STOP.
"""
from __future__ import absolute_import, division, print_function

import math
import time
from collections import deque


class RollingStats(object):
    """O(1) running mean/MAX/RMS for a fixed-size sliding window."""

    def __init__(self, window=200):
        self.window = int(window)
        self._buf = deque(maxlen=self.window)

    def push(self, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return
        self._buf.append(v)

    def mean(self):
        if not self._buf:
            return 0.0
        return sum(self._buf) / len(self._buf)

    def absmax(self):
        if not self._buf:
            return 0.0
        return max(abs(x) for x in self._buf)

    def rms(self):
        if not self._buf:
            return 0.0
        s = sum(x * x for x in self._buf)
        return math.sqrt(s / len(self._buf))

    def ratio_above(self, thresh):
        if not self._buf:
            return 0.0
        n = sum(1 for x in self._buf if abs(x) > thresh)
        return n / float(len(self._buf))

    def ratio_within(self, thresh):
        """Fraction of samples with |x| <= thresh (e.g. CTE within ±5cm)."""
        if not self._buf:
            return 0.0
        return 1.0 - self.ratio_above(thresh)

    def std(self):
        if not self._buf:
            return 0.0
        m = self.mean()
        s = sum((x - m) ** 2 for x in self._buf)
        return math.sqrt(s / len(self._buf))

    def percentile(self, q):
        """Linear-interpolated percentile (q in [0,100]) of the |raw| values.
        Used for latency p95 reporting. Self-contained (no numpy dependency)
        so the metrics module stays importable on a bare Jetson."""
        if not self._buf:
            return 0.0
        data = sorted(self._buf)
        if len(data) == 1:
            return data[0]
        q = max(0.0, min(100.0, float(q)))
        idx = (len(data) - 1) * q / 100.0
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return data[lo]
        frac = idx - lo
        return data[lo] * (1.0 - frac) + data[hi] * frac

    def __len__(self):
        return len(self._buf)


class JerkTracker(object):
    """Tracks d(value)/dt between calls (uses wall clock)."""
    def __init__(self, window=200):
        self.stats = RollingStats(window=window)
        self._last_v = None
        self._last_t = None

    def push(self, v, t=None):
        if t is None:
            t = time.time()
        if self._last_v is not None and self._last_t is not None:
            dt = max(t - self._last_t, 1e-6)
            self.stats.push((v - self._last_v) / dt)
        self._last_v = v
        self._last_t = t


class FpsCounter(object):
    """Simple low-jitter FPS counter (mean of last `window` deltas)."""
    def __init__(self, window=30):
        self.window = int(window)
        self._t = deque(maxlen=self.window)

    def tick(self, t=None):
        if t is None:
            t = time.time()
        self._t.append(t)

    def fps(self):
        if len(self._t) < 2:
            return 0.0
        dt = self._t[-1] - self._t[0]
        if dt <= 0:
            return 0.0
        return (len(self._t) - 1) / dt


class DriveStats(object):
    """Bundle the indicators used to compare CNN-LSTM vs MPC."""

    def __init__(self, window=400, cte_threshold_m=0.05):
        self.window = int(window)
        self.cte_threshold_m = float(cte_threshold_m)
        self.latency = RollingStats(window=window)
        self.cte = RollingStats(window=window)
        self.epsi = RollingStats(window=window)
        self.steer = RollingStats(window=window)
        self.throttle = RollingStats(window=window)
        self.steer_jerk = JerkTracker(window=window)
        self.fps = FpsCounter(window=30)
        self.stop_events = 0

    def update(self, *, latency_ms, cte_m, epsi_rad, steer_norm, throttle,
               stopped=False, t=None):
        if t is None:
            t = time.time()
        self.latency.push(latency_ms)
        self.cte.push(cte_m)
        self.epsi.push(epsi_rad)
        self.steer.push(steer_norm)
        self.throttle.push(throttle)
        self.steer_jerk.push(steer_norm, t=t)
        self.fps.tick(t=t)
        if stopped:
            self.stop_events += 1

    def snapshot(self):
        return {
            'samples':           len(self.latency),
            'latency_ms_mean':   self.latency.mean(),
            'latency_ms_max':    self.latency.absmax(),
            'cte_m_rms':         self.cte.rms(),
            'cte_m_max':         self.cte.absmax(),
            'cte_breach_ratio':  self.cte.ratio_above(self.cte_threshold_m),
            'epsi_rad_rms':      self.epsi.rms(),
            'epsi_rad_max':      self.epsi.absmax(),
            'steer_mean':        self.steer.mean(),
            'steer_max':         self.steer.absmax(),
            'steer_jerk_rms':    self.steer_jerk.stats.rms(),
            'throttle_mean':     self.throttle.mean(),
            'fps':               self.fps.fps(),
            'stop_events':       int(self.stop_events),
        }

    def format_loginfo(self):
        s = self.snapshot()
        return ("samples=%d  lat=%.1f/%.1fms  cte_rms=%+.3fm cte_max=%+.3fm "
                "(>5cm %.0f%%)  epsi_rms=%+.3frad  steer_jerk_rms=%+.2f/s  "
                "fps=%.1f  STOP=%d") % (
                    s['samples'],
                    s['latency_ms_mean'], s['latency_ms_max'],
                    s['cte_m_rms'], s['cte_m_max'],
                    100.0 * s['cte_breach_ratio'],
                    s['epsi_rad_rms'], s['steer_jerk_rms'],
                    s['fps'], s['stop_events'])
