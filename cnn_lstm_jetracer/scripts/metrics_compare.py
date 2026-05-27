#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
metrics_compare.py — quantitative comparison between MPC and CNN(ResNet).

Two input modes:

 (A) PREFERRED — metrics_observer CSVs (unified independent ruler):
        rosrun cnn_lstm_jetracer metrics_compare.py \\
            --mpc-csv ~/jetracer_metrics/mpc_<ts>.csv \\
            --cnn-csv ~/jetracer_metrics/cnn_<ts>.csv \\
            --out compare_lap.csv
     Both runs' CTE/EPSI come from the SAME classic-CV /lane/info ruler
     (see metrics_observer_node.py + metrics_{mpc,cnn}.launch), so the
     side-by-side numbers are directly and fairly comparable.

 (B) Legacy — rosbags of each controller's own debug topic:
        rosrun cnn_lstm_jetracer metrics_compare.py \\
            --mpc lap_mpc.bag --cnn_lstm lap_cnn.bag --out compare.csv
     Here the CNN cte is the network's OWN estimate (different ruler), so
     prefer mode (A) for the report.

KPIs (aligned with the project plan):
    * latency_ms        : mean & max  (target ≤ 30 ms)
    * cte_m             : RMS, MAX, ratio > 5cm   (target ≤ 5 cm)
    * epsi_rad          : RMS, MAX
    * steer_jerk        : RMS of d(steer_norm)/dt
    * throttle_mean     : average commanded throttle
    * stop_events       : count of zero-command frames

The bag path uses the SAME Float32MultiArray field order
    [steer_norm, throttle, cte, epsi, extra, latency_ms, x, y]
enforced by both the inference node and the MPC node. Neither mode requires
ROS to be running.
"""
from __future__ import absolute_import, division, print_function

import os
import sys
import csv as _csv
import math
import argparse

try:
    import rosbag
    _HAS_BAG = True
except Exception:
    rosbag = None
    _HAS_BAG = False


KEYS = ['steer_norm', 'throttle', 'cte', 'epsi', 'extra',
        'latency_ms', 'aux1', 'aux2']


def parse_observer_csv(path):
    """Read a metrics_observer_node CSV (the UNIFIED-ruler log) into the same
    record format the bag parser produces. This is the PREFERRED comparison
    input: both controllers' CTE/EPSI come from the identical classic-CV
    ruler, so the side-by-side numbers are directly comparable.

    Columns: t_rel,controller,cte_m,epsi_rad,detected,lane_curv,
             steer_norm,throttle,steer_jerk_s,latency_ms,lane_lost,event
    Only rows where detected==1 contribute CTE/EPSI (matches the observer).
    """
    rows = []
    if not os.path.isfile(path):
        print("[compare] WARN: csv not found: %s" % path)
        return rows
    with open(path, 'r') as f:
        for r in _csv.DictReader(f):
            try:
                detected = int(float(r.get('detected', '1')))
            except ValueError:
                detected = 1
            rec = {
                't': float(r['t_rel']) if r.get('t_rel') else 0.0,
                'steer_norm': _f(r.get('steer_norm')),
                'throttle':   _f(r.get('throttle')),
                'cte':  _f(r.get('cte_m'))  if detected else None,
                'epsi': _f(r.get('epsi_rad')) if detected else None,
                'latency_ms': _f(r.get('latency_ms')),
                'detected': detected,
            }
            rows.append(rec)
    return rows


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_bag(path, topic):
    if not _HAS_BAG:
        raise RuntimeError("python rosbag not available — install with "
                           "`sudo apt install python3-rosbag` or run on a "
                           "Jetson where ROS is sourced.")
    rows = []   # list of dicts
    if not os.path.isfile(path):
        print("[compare] WARN: bag not found: %s" % path)
        return rows
    with rosbag.Bag(path, 'r') as bag:
        for _, msg, t in bag.read_messages(topics=[topic]):
            data = list(getattr(msg, 'data', []))
            rec = {KEYS[i]: data[i] for i in range(min(len(data), len(KEYS)))}
            rec['t'] = t.to_sec()
            rows.append(rec)
    return rows


def stats(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    n = len(vals)
    mean = sum(vals) / n
    rms  = math.sqrt(sum(v * v for v in vals) / n)
    mx   = max(abs(v) for v in vals)
    return {'n': n, 'mean': mean, 'rms': rms, 'max': mx}


def ratio_above(values, thresh):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return 0.0
    return sum(1 for v in vals if abs(v) > thresh) / float(len(vals))


def steer_jerk_rms(records):
    """Compute RMS of d(steer_norm)/dt across consecutive samples."""
    if len(records) < 2:
        return 0.0
    s = 0.0
    n = 0
    prev_v, prev_t = None, None
    for r in records:
        v = r.get('steer_norm')
        t = r.get('t')
        if v is None or t is None:
            continue
        if prev_v is not None:
            dt = max(t - prev_t, 1e-3)
            d = (v - prev_v) / dt
            s += d * d
            n += 1
        prev_v, prev_t = v, t
    if n == 0:
        return 0.0
    return math.sqrt(s / n)


def stop_events(records):
    return sum(1 for r in records if abs(r.get('steer_norm', 0.0)) < 1e-4
                                      and abs(r.get('throttle',   0.0)) < 1e-4)


def report_one(label, records):
    if not records:
        print("\n%s : NO DATA" % label)
        return {}
    print("\n%s   (%d samples)" % (label, len(records)))

    def _key(k): return [r.get(k) for r in records]

    lat = stats(_key('latency_ms'))
    cte = stats(_key('cte'))
    eps = stats(_key('epsi'))
    thr = stats(_key('throttle'))
    breach_5cm = ratio_above(_key('cte'), 0.05)
    jerk = steer_jerk_rms(records)
    se = stop_events(records)

    out = {}
    if lat:
        out['lat_mean_ms'] = lat['mean']
        out['lat_max_ms']  = lat['max']
        print("  latency_ms     mean=%6.2f  max=%6.2f   (target ≤ 30)"
              % (lat['mean'], lat['max']))
    if cte:
        out['cte_rms_m']   = cte['rms']
        out['cte_max_m']   = cte['max']
        out['cte_breach_5cm'] = breach_5cm
        print("  cte_m           rms=%+.4f  max=%+.4f  >5cm=%.1f%%   (target ≤ 5 cm)"
              % (cte['rms'], cte['max'], 100.0 * breach_5cm))
    if eps:
        out['epsi_rms_rad'] = eps['rms']
        out['epsi_max_rad'] = eps['max']
        print("  epsi_rad        rms=%+.4f  max=%+.4f"
              % (eps['rms'], eps['max']))
    if thr:
        out['throttle_mean'] = thr['mean']
        print("  throttle        mean=%+.3f" % thr['mean'])
    out['steer_jerk_rms'] = jerk
    out['stop_events']    = se
    print("  steer_jerk_rms  %.3f /s" % jerk)
    print("  stop_events      %d" % se)
    return out


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mpc',      default='', help="MPC rosbag (/mpc/debug)")
    ap.add_argument('--cnn_lstm', default='',
                    help="CNN-LSTM rosbag (/cnnlstm/debug)")
    ap.add_argument('--mpc-topic',      default='/mpc/debug')
    ap.add_argument('--cnnlstm-topic',  default='/cnnlstm/debug')
    ap.add_argument('--mpc-csv',  default='',
                    help="MPC metrics_observer CSV (PREFERRED: unified ruler)")
    ap.add_argument('--cnn-csv',  default='',
                    help="CNN metrics_observer CSV (PREFERRED: unified ruler)")
    ap.add_argument('--out',      default='', help="CSV path (optional)")
    return ap.parse_args()


def main():
    args = parse_args()
    # PREFERRED: observer CSVs (unified independent ruler for both controllers)
    if args.mpc_csv or args.cnn_csv:
        mpc_rec = parse_observer_csv(args.mpc_csv) if args.mpc_csv else []
        cnn_rec = parse_observer_csv(args.cnn_csv) if args.cnn_csv else []
        ruler = "independent classic-CV ruler (fair / same for both)"
    else:
        mpc_rec = parse_bag(args.mpc, args.mpc_topic) if args.mpc else []
        cnn_rec = parse_bag(args.cnn_lstm, args.cnnlstm_topic) \
            if args.cnn_lstm else []
        ruler = "each controller's OWN debug topic (CNN cte is estimated)"

    print("=" * 72)
    print("  Comparison: MPC vs CNN(ResNet)   (Cham-bit Design Term 2026)")
    print("  ruler: %s" % ruler)
    print("=" * 72)

    m = report_one("MPC   ", mpc_rec)
    c = report_one("CNN(ResNet)", cnn_rec)

    if args.out and (m or c):
        with open(args.out, 'w') as f:
            keys = sorted(set(list(m.keys()) + list(c.keys())))
            f.write('metric,mpc,cnn\n')
            for k in keys:
                f.write('%s,%s,%s\n' % (k, m.get(k, ''), c.get(k, '')))
        print("\n[compare] CSV written -> %s" % args.out)


if __name__ == '__main__':
    main()
