# -*- coding: utf-8 -*-
"""
lane_utils.py  (rebuild v0.2.0)

Lane detection utilities tuned for:
  - grey background, ORANGE outer lanes, WHITE dashed center line
  - the WHITE dashed line MUST be rejected, only the orange lanes
    drive the center estimation
  - asymmetric exposure: the right lane is often visibly dimmer than the
    left lane, so the right-side recovery is more aggressive

Coordinate convention (right-positive):
  cte  > 0  : car is to the RIGHT of lane center
  epsi > 0  : car heading is to the RIGHT of lane heading
  steer> 0  : right turn

BEV image conventions:
  y = 0      : top    of image (far ahead)
  y = h-1    : bottom of image (near car)
  x = 0      : left
  x = w-1    : right
  forward direction in world frame = -y_image
"""
from __future__ import absolute_import, division, print_function

import cv2
import numpy as np


# ============================================================================
#  ROS Image <-> numpy (no cv_bridge dependency)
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
    if frame.ndim == 2:
        msg.height, msg.width = frame.shape
        msg.encoding = 'mono8'
        msg.step = msg.width
    else:
        msg.height, msg.width = frame.shape[:2]
        msg.encoding = encoding
        msg.step = msg.width * frame.shape[2]
    msg.data = frame.tobytes()
    return msg


# ============================================================================
#  BEV (perspective warp)  - supports asymmetric trapezoid for off-center cam
# ============================================================================

def get_bev_matrix(img_w, img_h,
                   top_w_ratio, bot_w_ratio,
                   top_y_ratio, bot_y_ratio=1.0,
                   x_offset_px=0,
                   asym_top_px=0, asym_bot_px=0):
    """
    Build perspective transform M from camera frame to BEV.

    top_w_ratio   : trapezoid TOP width / image_w     (0..1)
    bot_w_ratio   : trapezoid BOTTOM width / image_w  (0..1)
    top_y_ratio   : trapezoid TOP y / image_h         (0..1, 0 = image top)
    bot_y_ratio   : trapezoid BOT y / image_h         (0..1, 1 = image bot)
    x_offset_px   : shift WHOLE trapezoid horizontally (+ right)
    asym_top_px   : shift only TOP corners            (+ right, used for tilt)
    asym_bot_px   : shift only BOT corners            (+ right)
    """
    tw = img_w * float(top_w_ratio) / 2.0
    bw = img_w * float(bot_w_ratio) / 2.0
    ty = img_h * float(top_y_ratio)
    by = img_h * float(bot_y_ratio)
    cx = img_w / 2.0 + float(x_offset_px)
    src = np.float32([
        [cx - tw + asym_top_px, ty],
        [cx + tw + asym_top_px, ty],
        [cx + bw + asym_bot_px, by],
        [cx - bw + asym_bot_px, by],
    ])
    dst = np.float32([
        [0,     0],
        [img_w, 0],
        [img_w, img_h],
        [0,     img_h],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    M_inv = cv2.getPerspectiveTransform(dst, src)
    return M, M_inv, src


# ============================================================================
#  Preprocess: CLAHE + HSV inRange + white rejection + morphology
# ============================================================================

# stateful CLAHE on V channel, kept module-global to avoid per-frame realloc
_CLAHE_V = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
_CLAHE_L = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess_hsv(frame, p):
    """
    Returns binary mask (uint8, 0/255) of ORANGE lanes only.

    Strategy
    --------
    1) LAB-CLAHE on L channel  -> compensate uneven lighting (esp. right side
       being dimmer than left)
    2) Convert to HSV with CLAHE on V too (double-pass equalisation)
    3) inRange on (H, S, V) with H wrap-around for orange
    4) HARD white-rejection mask: pixels with very low S AND high V are
       definitely NOT orange -> kill them.   This is the key step that
       removes the WHITE dashed center line even when its V/H accidentally
       enters the orange band.
    5) Morphology: open (3x3) to despeckle, close (5x5) to fill
    5b) Canny edge fusion (feature_mode): HSV color mask OR Canny lane-edges,
        where Canny is intersected with the dilated orange ROI so only the
        lane boundaries survive (background + white center line stay rejected)
    6) vertical close (1xK) to reconnect dashed orange segments, then
       connected-component area filter
    """
    # ---- 1) LAB-CLAHE ------------------------------------------------------
    if int(p.get('use_clahe', 1)):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        L, A, B = cv2.split(lab)
        L = _CLAHE_L.apply(L)
        lab = cv2.merge((L, A, B))
        frame_eq = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        frame_eq = frame

    # ---- 2) HSV ------------------------------------------------------------
    hsv = cv2.cvtColor(frame_eq, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    if int(p.get('use_clahe', 1)):
        v_ch = _CLAHE_V.apply(v_ch)
    hsv = cv2.merge((h_ch, s_ch, v_ch))

    h_min, h_max = int(p['h_min']), int(p['h_max'])
    s_lo = np.uint8(p['s_min']); s_hi = np.uint8(p['s_max'])
    v_lo = np.uint8(p['v_min']); v_hi = np.uint8(p['v_max'])

    if h_min <= h_max:
        mask = cv2.inRange(hsv,
                           np.array([h_min, s_lo, v_lo], dtype=np.uint8),
                           np.array([h_max, s_hi, v_hi], dtype=np.uint8))
    else:
        # hue wrap-around (orange wraps very rarely, but stay safe for red)
        m1 = cv2.inRange(hsv,
                         np.array([h_min, s_lo, v_lo], dtype=np.uint8),
                         np.array([179,   s_hi, v_hi], dtype=np.uint8))
        m2 = cv2.inRange(hsv,
                         np.array([0,     s_lo, v_lo], dtype=np.uint8),
                         np.array([h_max, s_hi, v_hi], dtype=np.uint8))
        mask = cv2.bitwise_or(m1, m2)

    # ---- 4) Hard white rejection -----------------------------------------
    # WHITE pixels in HSV: S close to 0, V close to 255.
    # If we treat anything with S < white_s_max AND V > white_v_min as
    # "definitely not orange", we eliminate the dashed center line cleanly
    # without making the HSV upper bounds too tight.
    white_s_max = int(p.get('white_s_max', 70))
    white_v_min = int(p.get('white_v_min', 170))
    white_mask = ((s_ch < white_s_max) & (v_ch > white_v_min)).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(white_mask))

    # ---- 5) Morphology ----------------------------------------------------
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)

    # ---- 5b) Canny edge fusion (condition 2: HSV + Canny + BEV + polyfit) -
    # feature_mode: 0 = color only (skip Canny)
    #               1 = edges only  (Canny restricted to the orange ROI)
    #               2 = fusion      (color OR lane-edges)  [default]
    # The Canny edges are intersected with a DILATED color ROI so that only
    # the orange-lane boundaries survive — the grey-on-grey background edges
    # and the WHITE dashed center line (outside the orange region) are
    # rejected, preserving the colour-based white-rejection design.
    feature_mode = int(p.get('feature_mode', 2))
    if feature_mode != 0:
        c_lo = int(p.get('canny_low', 50))
        c_hi = int(p.get('canny_high', 150))
        gray = cv2.cvtColor(frame_eq, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, c_lo, c_hi)
        roi_dil = int(p.get('canny_roi_dilate', 15))
        if roi_dil > 0:
            kroi = cv2.getStructuringElement(cv2.MORPH_RECT,
                                             (roi_dil, roi_dil))
            color_roi = cv2.dilate(mask, kroi)
        else:
            color_roi = mask
        lane_edges = cv2.bitwise_and(edges, color_roi)
        # thicken edges so the sliding window has area to latch onto
        lane_edges = cv2.dilate(lane_edges, k3)
        if feature_mode == 1:
            mask = lane_edges
        else:  # fusion
            mask = cv2.bitwise_or(mask, lane_edges)

    dv = int(p.get('dilate_vertical', 7) or 0)
    if dv > 0:
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(1, dv)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kv)

    # ---- 6) Connected-component area filter -------------------------------
    min_area = int(p.get('min_blob_area', 60))
    if min_area > 0:
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n_lbl > 1:
            keep = np.zeros_like(mask)
            for i in range(1, n_lbl):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    keep[lbl == i] = 255
            mask = keep
    return mask


# ============================================================================
#  Sliding window with lane-width prior  (the key fix for right-lane fade)
# ============================================================================

def _find_two_peaks(histogram, min_sep_px, min_height):
    """
    Find the TWO strongest, sufficiently-separated peaks in `histogram`.
    Returns (peak_l, peak_r) or (peak_l, None) / (None, None) when poor.
    """
    w = histogram.shape[0]
    if histogram.max() < min_height:
        return None, None

    # smooth histogram (helps when the lane is dashed)
    k = max(5, int(w * 0.02))
    if k % 2 == 0:
        k += 1
    kernel = np.ones(k, dtype=np.float32) / k
    smooth = np.convolve(histogram.astype(np.float32), kernel, mode='same')

    p1 = int(np.argmax(smooth))
    # mask out neighborhood of first peak then look again
    mask = smooth.copy()
    lo = max(0, p1 - int(min_sep_px))
    hi = min(w, p1 + int(min_sep_px))
    mask[lo:hi] = 0.0
    if mask.max() < min_height * 0.4:
        # only one good peak
        return (p1, None) if p1 < w // 2 else (None, p1)

    p2 = int(np.argmax(mask))
    # order left, right
    if p1 <= p2:
        return p1, p2
    return p2, p1


def sliding_window(binary_bev, n_windows=10, margin=70, minpix=25,
                   expected_lane_width_px=None, draw=True):
    """
    Robust sliding window:
      - histogram-based dual peak with min separation = 0.6 * expected_lane_width
      - if only one peak found, recover the missing side by lane_width_px
        offset and run window on the recovered side too
      - the missing-side window is widened (margin * 1.5) and uses
        a relaxed minpix (minpix // 2) since that lane is fainter
    """
    h, w = binary_bev.shape

    # histogram from the lower half of the BEV (where lanes are closest)
    histogram = np.sum(binary_bev[h // 2:, :], axis=0)

    if expected_lane_width_px is None:
        expected_lane_width_px = w * 0.55
    min_sep = max(60.0, expected_lane_width_px * 0.6)

    leftx_base, rightx_base = _find_two_peaks(
        histogram, min_sep_px=min_sep, min_height=minpix * 4)

    # ---- recover missing base -------------------------------------------
    side_recovered = 'none'
    if leftx_base is None and rightx_base is not None:
        leftx_base = int(rightx_base - expected_lane_width_px)
        leftx_base = int(np.clip(leftx_base, margin, w - 1 - margin))
        side_recovered = 'left'
    elif rightx_base is None and leftx_base is not None:
        rightx_base = int(leftx_base + expected_lane_width_px)
        rightx_base = int(np.clip(rightx_base, margin, w - 1 - margin))
        side_recovered = 'right'
    elif leftx_base is None and rightx_base is None:
        # nothing detected: seed at quarter / three-quarter
        leftx_base = w // 4
        rightx_base = 3 * w // 4
        side_recovered = 'both'

    win_h = max(1, h // n_windows)
    nzy, nzx = binary_bev.nonzero()

    leftx_cur, rightx_cur = int(leftx_base), int(rightx_base)
    left_inds, right_inds = [], []

    if draw:
        debug_img = cv2.cvtColor(binary_bev, cv2.COLOR_GRAY2BGR)
    else:
        debug_img = None

    # if a side was recovered, widen its margin and lower its minpix
    l_margin = margin
    r_margin = margin
    l_minpix = minpix
    r_minpix = minpix
    if side_recovered in ('left', 'both'):
        l_margin = int(margin * 1.6)
        l_minpix = max(8, minpix // 2)
    if side_recovered in ('right', 'both'):
        r_margin = int(margin * 1.6)
        r_minpix = max(8, minpix // 2)

    for win in range(n_windows):
        y_lo = h - (win + 1) * win_h
        y_hi = h - win * win_h
        xl_lo = leftx_cur  - l_margin
        xl_hi = leftx_cur  + l_margin
        xr_lo = rightx_cur - r_margin
        xr_hi = rightx_cur + r_margin

        if debug_img is not None:
            cv2.rectangle(debug_img, (xl_lo, y_lo), (xl_hi, y_hi),
                          (0, 255, 0), 1)
            cv2.rectangle(debug_img, (xr_lo, y_lo), (xr_hi, y_hi),
                          (0, 0, 255), 1)

        good_l = ((nzy >= y_lo) & (nzy < y_hi) &
                  (nzx >= xl_lo) & (nzx < xl_hi)).nonzero()[0]
        good_r = ((nzy >= y_lo) & (nzy < y_hi) &
                  (nzx >= xr_lo) & (nzx < xr_hi)).nonzero()[0]

        left_inds.append(good_l)
        right_inds.append(good_r)

        if len(good_l) > l_minpix:
            leftx_cur = int(np.mean(nzx[good_l]))
        if len(good_r) > r_minpix:
            rightx_cur = int(np.mean(nzx[good_r]))

    left_inds  = np.concatenate(left_inds)  if left_inds  else np.array([], dtype=np.int64)
    right_inds = np.concatenate(right_inds) if right_inds else np.array([], dtype=np.int64)

    leftx, lefty   = nzx[left_inds],  nzy[left_inds]
    rightx, righty = nzx[right_inds], nzy[right_inds]
    return leftx, lefty, rightx, righty, debug_img, leftx_base, rightx_base


# ============================================================================
#  Polynomial fit + EMA smoothing + single-lane recovery
# ============================================================================

class PolySmoother(object):
    def __init__(self, alpha=0.6):
        self.alpha = float(alpha)
        self.poly = None

    def update(self, new_poly):
        if new_poly is None:
            return self.poly
        if self.poly is None or self.poly.shape != new_poly.shape:
            self.poly = new_poly.copy()
        else:
            self.poly = self.alpha * new_poly + (1.0 - self.alpha) * self.poly
        return self.poly

    def reset(self):
        self.poly = None


def fit_lane_polys(leftx, lefty, rightx, righty,
                   min_pts=20,
                   img_h=None, img_w=None,
                   last_lane_width_px=None,
                   width_lp_alpha=0.3):
    """
    Returns
    -------
    center_poly       : (3,) ndarray  a*y^2 + b*y + c  (x as a function of y)
    lane_width_px     : EMA-filtered lane width measured at the image bottom
    mode              : 'both' / 'left' / 'right' / 'none'
    """
    has_left  = leftx.size  >= min_pts
    has_right = rightx.size >= min_pts

    default_w = (img_w * 0.55) if img_w else 250.0
    lane_width_px = last_lane_width_px if last_lane_width_px is not None else default_w

    if has_left and has_right:
        left_fit  = np.polyfit(lefty,  leftx,  2)
        right_fit = np.polyfit(righty, rightx, 2)
        center_fit = 0.5 * (left_fit + right_fit)
        if img_h is not None:
            y_eval = float(img_h - 1)
            lx = left_fit[0]  * y_eval**2 + left_fit[1]  * y_eval + left_fit[2]
            rx = right_fit[0] * y_eval**2 + right_fit[1] * y_eval + right_fit[2]
            new_w = abs(rx - lx)
            if img_w and (img_w * 0.25 < new_w < img_w * 1.1):
                # EMA filter the lane width so noisy single-frame widths
                # don't flood the centerline reconstruction
                lane_width_px = (width_lp_alpha * new_w +
                                 (1.0 - width_lp_alpha) * lane_width_px)
        return center_fit, lane_width_px, 'both'

    if has_left:
        left_fit = np.polyfit(lefty, leftx, 2)
        center_fit = left_fit.copy()
        center_fit[2] += lane_width_px / 2.0
        return center_fit, lane_width_px, 'left'

    if has_right:
        right_fit = np.polyfit(righty, rightx, 2)
        center_fit = right_fit.copy()
        center_fit[2] -= lane_width_px / 2.0
        return center_fit, lane_width_px, 'right'

    return None, lane_width_px, 'none'


# ============================================================================
#  CTE / EPSI (look-ahead) and BEV scaling
# ============================================================================

def compute_cte_epsi(center_poly, img_w, img_h,
                     px_to_m_x, px_to_m_y,
                     lookahead_m=0.30):
    """
    Returns
    -------
    cte_m            : positive = car is to the RIGHT of lane center
    epsi_rad         : positive = car heading is to the RIGHT of lane heading
    lookahead_y_px   : y pixel coordinate of the lookahead sample (for viz)
    """
    if center_poly is None:
        return 0.0, 0.0, img_h - 1

    car_y_px = float(img_h - 1)
    car_x_px = float(img_w) / 2.0

    lookahead_px = lookahead_m / max(px_to_m_y, 1e-6)
    y_eval = max(0.0, car_y_px - lookahead_px)

    a, b, c = (float(center_poly[0]),
               float(center_poly[1]),
               float(center_poly[2]))
    lane_x = a * y_eval**2 + b * y_eval + c

    # CTE in physical units (positive = car right of lane)
    cte_px = car_x_px - lane_x
    cte_m = cte_px * px_to_m_x

    # Heading error:
    #   slope_px = dx/dy (BEV pixels, image y axis points DOWN)
    #   forward direction in world is -y_image, so a positive slope_px means
    #   "as we move forward (y decreases), x DECREASES"  ->  lane curves LEFT
    #   ahead -> lane heading is NEGATIVE (left).
    #   In physical: dx/df = slope_px * px_to_m_x / (-px_to_m_y)
    #                      = -slope_px * px_to_m_x / px_to_m_y
    #   lane_heading = atan(dx/df)
    #   car_heading = 0
    #   epsi = car_heading - lane_heading = -atan(-slope_px*scale)
    #        = atan( slope_px * px_to_m_x / px_to_m_y )
    slope_px = 2.0 * a * y_eval + b
    epsi = float(np.arctan(slope_px * px_to_m_x / max(px_to_m_y, 1e-6)))
    return float(cte_m), float(epsi), y_eval


def compute_bev_scales(img_w, img_h,
                       lane_width_px, lane_width_m,
                       view_depth_m):
    if lane_width_px is None or lane_width_px <= 1e-3:
        lane_width_px = img_w * 0.55
    px_to_m_x = float(lane_width_m) / float(lane_width_px)
    px_to_m_y = float(view_depth_m) / float(img_h)
    return px_to_m_x, px_to_m_y


def compute_lane_curvature(center_poly, y_eval_px, px_to_m_x, px_to_m_y):
    """
    Returns physical lane curvature kappa [1/m] at y_eval_px.
        kappa = |y''| / (1 + y'^2)^(3/2)
    in BEV-pixel space, then scale.
    """
    if center_poly is None:
        return 0.0
    a, b = float(center_poly[0]), float(center_poly[1])
    denom = (1.0 + (2.0 * a * y_eval_px + b) ** 2) ** 1.5
    curv_px = 2.0 * a / max(denom, 1e-9)
    return float(curv_px / max(px_to_m_x, 1e-6))
