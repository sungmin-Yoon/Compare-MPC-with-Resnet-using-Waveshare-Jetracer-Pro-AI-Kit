#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lane_detection_node.py  (rebuild v0.2.0)

Pipeline
--------
  /csi_cam_0/image_raw  (sensor_msgs/Image, bgr8 or rgb8)
        v   imgmsg_to_cv2  +  optional undistort
        v   LAB-CLAHE  +  HSV-CLAHE
        v   inRange (hue wrap supported) +  HARD white rejection
        v   morphology + connected-component filter
        v   BEV perspective warp
        v   sliding window with lane-width prior
        v   2nd-order polyfit  +  EMA smoothing
        v   look-ahead CTE / EPSI / curvature
  /lane/info        Float32MultiArray [cte_m, epsi_rad, detected, lane_curv]
  /lane/debug_img   sensor_msgs/Image (bgr8)
  /lane/binary      sensor_msgs/Image (mono8) AFTER BEV  (if ~publish_binary)
  /lane/mask_raw    sensor_msgs/Image (mono8) BEFORE BEV (if ~publish_binary)
"""

import os
import glob
import yaml
import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from dynamic_reconfigure.server import Server
from mpc_jetracer.cfg import HSVParamsConfig

from mpc_jetracer.lane_utils import (
    imgmsg_to_cv2, cv2_to_imgmsg,
    get_bev_matrix, preprocess_hsv, sliding_window,
    PolySmoother, fit_lane_polys, compute_cte_epsi, compute_bev_scales,
    compute_lane_curvature,
)


# ============================================================================
#  runtime parameter container (mirrors HSVParams.cfg defaults)
# ============================================================================
params = {
    # NOTE: defaults assume the camera records orange tape as MAGENTA
    # (HSV H ~ 140-178). h_min(135) > h_max(20) triggers the hue wrap-around
    # path so we catch H >= 135 OR H <= 20.  If your camera reproduces
    # the orange faithfully (BGR ~ (20,128,255)), set h_min=0, h_max=25.
    'h_min': 135, 'h_max': 20,
    's_min': 40, 's_max': 255,
    'v_min': 100, 'v_max': 220,
    'use_clahe': 1,
    'min_blob_area': 30,
    'white_s_max': 60,
    'white_v_min': 120,
    # --- Canny edge fusion (condition 2) ---
    'feature_mode': 2,        # 0=color only, 1=edges only, 2=fusion (HSV+Canny)
    'canny_low': 50,
    'canny_high': 150,
    'canny_roi_dilate': 15,   # px: restrict Canny to dilated orange ROI
    'bev_top_width': 5,
    'bev_bottom_width': 10,
    'bev_top_y': 5,
    'bev_bottom_y': 10,
    'bev_x_offset': 0,
    'bev_asym_top': 0,
    'bev_asym_bot': 0,
    'n_windows': 10,
    'win_margin': 70,
    'win_minpix': 25,
    'lookahead_m': 0.35,
    'lane_width_m': 0.30,
    'view_depth_m': 0.90,
    'poly_ema_alpha': 0.55,
    'lost_limit': 12,
    'dilate_vertical': 7,
}


def reconfigure_callback(config, level):
    global params
    for k in list(params.keys()):
        if hasattr(config, k):
            params[k] = getattr(config, k)
    rospy.loginfo_throttle(2.0,
        "[lane] HSV=(%d~%d,%d~%d,%d~%d) Wreject(s<%d,v>%d) CLAHE=%d "
        "BEV(tw/bw/ty/by/ox/at/ab)=%d/%d/%d/%d/%+d/%+d/%+d "
        "win(N/m/mp)=%d/%d/%d look=%.2f lw=%.2f vd=%.2f dilV=%d",
        params['h_min'], params['h_max'],
        params['s_min'], params['s_max'],
        params['v_min'], params['v_max'],
        params['white_s_max'], params['white_v_min'],
        params['use_clahe'],
        params['bev_top_width'], params['bev_bottom_width'],
        params['bev_top_y'], params['bev_bottom_y'],
        params['bev_x_offset'], params['bev_asym_top'], params['bev_asym_bot'],
        params['n_windows'], params['win_margin'], params['win_minpix'],
        params['lookahead_m'], params['lane_width_m'], params['view_depth_m'],
        params['dilate_vertical'])
    return config


# ============================================================================
#  debug visualization
# ============================================================================
def draw_debug(frame, binary_bev, win_img,
               center_poly, M_inv,
               cte_m, epsi_rad, detected, mode, src_pts,
               lookahead_y_px=None,
               base_l=None, base_r=None,
               lane_width_px=None,
               solve_ms=None):
    h, w = frame.shape[:2]
    debug = frame.copy()

    pts = src_pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(debug, [pts], True, (255, 255, 0), 2)

    if center_poly is not None:
        ploty = np.linspace(0, binary_bev.shape[0] - 1, binary_bev.shape[0])
        cx = (center_poly[0] * ploty ** 2 +
              center_poly[1] * ploty +
              center_poly[2])
        bev_pts = np.array([np.transpose(np.vstack([cx, ploty]))],
                           dtype=np.float32)
        try:
            orig_pts = cv2.perspectiveTransform(bev_pts, M_inv)
            cv2.polylines(debug, [orig_pts.astype(np.int32)],
                          False, (0, 255, 255), 3)
        except cv2.error:
            pass

        if lookahead_y_px is not None:
            la_x = (center_poly[0] * lookahead_y_px ** 2 +
                    center_poly[1] * lookahead_y_px +
                    center_poly[2])
            la_pt = np.array([[[la_x, lookahead_y_px]]], dtype=np.float32)
            try:
                la_orig = cv2.perspectiveTransform(la_pt, M_inv)
                p = la_orig[0, 0].astype(int)
                cv2.circle(debug, tuple(p), 8, (0, 0, 255), -1)
            except cv2.error:
                pass

    color = (0, 255, 0) if detected else (0, 0, 255)
    cv2.putText(debug, "CTE: {:+.3f} m".format(cte_m),
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(debug, "EPSI: {:+.3f} rad".format(epsi_rad),
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(debug, "Lane: {}".format(mode.upper()),
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if lane_width_px is not None:
        cv2.putText(debug, "LWpx: {:.0f}".format(lane_width_px),
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (200, 200, 0), 2)
    if solve_ms is not None:
        cv2.putText(debug, "T: {:.1f} ms".format(solve_ms),
                    (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (180, 180, 255), 2)

    cv2.line(debug, (w // 2, h - 60), (w // 2, h - 1), (255, 0, 255), 2)

    if base_l is not None and base_r is not None:
        bh = binary_bev.shape[0]
        base_pts = np.array([[[float(base_l), float(bh - 1)],
                              [float(base_r), float(bh - 1)]]],
                            dtype=np.float32)
        try:
            base_orig = cv2.perspectiveTransform(base_pts, M_inv)
            pl = base_orig[0, 0].astype(int)
            pr = base_orig[0, 1].astype(int)
            cv2.circle(debug, tuple(pl), 6, (0, 255, 0), -1)
            cv2.circle(debug, tuple(pr), 6, (0, 0, 255), -1)
        except cv2.error:
            pass

    if win_img is not None:
        sw, sh = w // 2, h // 2
        small = cv2.resize(win_img, (sw, sh))
        x_start = (w - sw) // 2
        debug[0:sh, x_start:x_start + sw] = small
    return debug


# ============================================================================
#  camera calibration (undistort)
# ============================================================================
_undist_map1 = None
_undist_map2 = None


def _candidate_calib_paths():
    home = os.path.expanduser('~')
    cands = [
        os.path.join(home, 'catkin_ws/src/jetracer_ros/config/camera_calibration/cam_640x480.yaml'),
        os.path.join(home, 'jetracer_ros/config/camera_calibration/cam_640x480.yaml'),
        os.path.join(home, 'camera_calibration/cam_640x480.yaml'),
        os.path.join(home, '.ros/camera_info/csi_cam_0.yaml'),
        os.path.join(home, '.ros/camera_info/csi_camera.yaml'),
    ]
    cands += sorted(glob.glob(
        os.path.join(home, 'catkin_ws/src/jetracer_ros/config/camera_calibration/cam_*.yaml')))
    cands += sorted(glob.glob(
        os.path.join(home, 'catkin_ws/src/*/config/camera_calibration/cam_*.yaml')))
    seen, uniq = set(), []
    for c in cands:
        if c and c not in seen and os.path.isfile(c):
            seen.add(c); uniq.append(c)
    return uniq


def load_camera_calibration(yaml_path):
    global _undist_map1, _undist_map2
    try:
        with open(yaml_path, 'r') as f:
            cal = yaml.safe_load(f)
        K = np.array(cal['camera_matrix']['data'],
                     dtype=np.float64).reshape(3, 3)
        D = np.array(cal['distortion_coefficients']['data'],
                     dtype=np.float64)
        w = int(cal['image_width']); h = int(cal['image_height'])
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 1, (w, h))
        _undist_map1, _undist_map2 = cv2.initUndistortRectifyMap(
            K, D, None, new_K, (w, h), cv2.CV_16SC2)
        rospy.loginfo("[lane] calibration loaded: %s (%dx%d)", yaml_path, w, h)
        return True
    except Exception as e:
        rospy.logwarn("[lane] calibration load failed (%s): %s",
                      yaml_path, str(e))
        return False


def auto_load_calibration(explicit_path=None):
    if explicit_path and os.path.isfile(explicit_path):
        if load_camera_calibration(explicit_path):
            return True
        rospy.logwarn("[lane] explicit calib failed, trying defaults...")
    for p in _candidate_calib_paths():
        if load_camera_calibration(p):
            return True
    rospy.logwarn("[lane] no camera calibration found. Undistort disabled.")
    return False


# ============================================================================
#  node state
# ============================================================================
pub_info = None
pub_debug = None
pub_binary = None       # post-BEV binary mask
pub_mask_raw = None     # pre-BEV HSV mask (diagnostic)
smoother = PolySmoother(alpha=0.55)
last_lane_width_px = None
last_valid_poly = None
lost_frames = 0


def image_callback(msg):
    global last_lane_width_px, last_valid_poly, lost_frames, smoother

    t0 = rospy.Time.now()

    try:
        frame = imgmsg_to_cv2(msg)
    except Exception as e:
        rospy.logwarn_throttle(2.0, "[lane] imgmsg_to_cv2 failed: %s", str(e))
        return

    if _undist_map1 is not None:
        if (_undist_map1.shape[0] == frame.shape[0] and
                _undist_map1.shape[1] == frame.shape[1]):
            frame = cv2.remap(frame, _undist_map1, _undist_map2,
                              cv2.INTER_LINEAR)

    h, w = frame.shape[:2]
    p = params.copy()

    binary = preprocess_hsv(frame, p)

    M, M_inv, src_pts = get_bev_matrix(
        w, h,
        p['bev_top_width'] / 10.0,
        p['bev_bottom_width'] / 10.0,
        p['bev_top_y'] / 10.0,
        bot_y_ratio=p.get('bev_bottom_y', 10) / 10.0,
        x_offset_px=int(p.get('bev_x_offset', 0)),
        asym_top_px=int(p.get('bev_asym_top', 0)),
        asym_bot_px=int(p.get('bev_asym_bot', 0)),
    )
    binary_bev = cv2.warpPerspective(binary, M, (w, h),
                                     flags=cv2.INTER_NEAREST,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0)

    leftx, lefty, rightx, righty, win_img, base_l, base_r = sliding_window(
        binary_bev,
        n_windows=int(p['n_windows']),
        margin=int(p['win_margin']),
        minpix=int(p['win_minpix']),
        expected_lane_width_px=last_lane_width_px,
        draw=True,
    )

    center_poly, lane_width_px, mode = fit_lane_polys(
        leftx, lefty, rightx, righty,
        min_pts=20, img_h=h, img_w=w,
        last_lane_width_px=last_lane_width_px,
    )

    detected = (center_poly is not None)
    if detected:
        if mode == 'both':
            last_lane_width_px = lane_width_px
        smoother.alpha = float(p['poly_ema_alpha'])
        center_poly = smoother.update(center_poly)
        last_valid_poly = center_poly.copy()
        lost_frames = 0
    else:
        lost_frames += 1
        if lost_frames <= int(p['lost_limit']) and last_valid_poly is not None:
            center_poly = last_valid_poly
            detected = True
            mode = 'hold'
            rospy.logwarn_throttle(1.0,
                "[lane] lost frame -> hold last poly (%d/%d)",
                lost_frames, int(p['lost_limit']))
        else:
            smoother.reset()
            last_valid_poly = None

    px_to_m_x, px_to_m_y = compute_bev_scales(
        w, h, last_lane_width_px,
        lane_width_m=float(p['lane_width_m']),
        view_depth_m=float(p['view_depth_m']),
    )

    if detected and center_poly is not None:
        cte_m, epsi_rad, look_y = compute_cte_epsi(
            center_poly, w, h, px_to_m_x, px_to_m_y,
            lookahead_m=float(p['lookahead_m']),
        )
        lane_curv = compute_lane_curvature(
            center_poly, look_y, px_to_m_x, px_to_m_y)
    else:
        cte_m, epsi_rad, look_y, lane_curv = 0.0, 0.0, h - 1, 0.0

    info_msg = Float32MultiArray()
    info_msg.data = [
        float(cte_m),
        float(epsi_rad),
        float(1.0 if detected else 0.0),
        float(lane_curv),
    ]
    pub_info.publish(info_msg)

    solve_ms = (rospy.Time.now() - t0).to_sec() * 1000.0
    debug_img = draw_debug(frame, binary_bev, win_img,
                           center_poly, M_inv,
                           cte_m, epsi_rad, detected, mode, src_pts,
                           lookahead_y_px=look_y,
                           base_l=base_l, base_r=base_r,
                           lane_width_px=last_lane_width_px,
                           solve_ms=solve_ms)
    pub_debug.publish(cv2_to_imgmsg(debug_img,
                                    header_stamp=rospy.Time.now(),
                                    encoding='bgr8'))
    if pub_binary is not None:
        pub_binary.publish(cv2_to_imgmsg(binary_bev,
                                         header_stamp=rospy.Time.now(),
                                         encoding='mono8'))
    if pub_mask_raw is not None:
        pub_mask_raw.publish(cv2_to_imgmsg(binary,
                                           header_stamp=rospy.Time.now(),
                                           encoding='mono8'))


def main():
    global pub_info, pub_debug, pub_binary, pub_mask_raw

    rospy.init_node('lane_detection_node', anonymous=False)
    Server(HSVParamsConfig, reconfigure_callback)

    explicit_calib = rospy.get_param('~camera_calibration', '')
    auto_load_calibration(explicit_calib if explicit_calib else None)

    image_topic  = rospy.get_param('~image_in',       '/csi_cam_0/image_raw')
    debug_binary = bool(rospy.get_param('~publish_binary', False))

    pub_info  = rospy.Publisher('/lane/info',      Float32MultiArray, queue_size=1)
    pub_debug = rospy.Publisher('/lane/debug_img', Image,             queue_size=1)
    if debug_binary:
        pub_binary   = rospy.Publisher('/lane/binary',   Image, queue_size=1)
        pub_mask_raw = rospy.Publisher('/lane/mask_raw', Image, queue_size=1)

    rospy.Subscriber(image_topic, Image, image_callback,
                     queue_size=1, buff_size=2 ** 24)

    rospy.loginfo("[lane] %s -> /lane/info /lane/debug_img", image_topic)
    rospy.spin()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
