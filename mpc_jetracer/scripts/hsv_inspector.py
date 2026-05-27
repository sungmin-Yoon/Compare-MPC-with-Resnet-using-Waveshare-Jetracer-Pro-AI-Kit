#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hsv_inspector.py  --  one-shot HSV diagnostic

Grabs ONE frame from /csi_cam_0/image_raw (or whatever ~image_in is) and
prints HSV statistics for several regions, then exits.

This tells you whether the orange lane is actually in the H range you expect.

Usage on the Jetson:
    # make sure the camera is publishing (e.g. lane_only.launch is running)
    rosrun mpc_jetracer hsv_inspector.py
        ─ scan bottom-left / bottom-center / bottom-right ROIs
        ─ also dumps the image to /tmp/hsv_inspector_dump.png so you can
          eyedrop it offline.

Optional: change which pixel rectangles are scanned with rosparams
    ~roi_y0 (default 360)
    ~roi_y1 (default 460)
"""
import os
import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
import sys

# allow importing lane_utils from the package src dir directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mpc_jetracer.lane_utils import imgmsg_to_cv2


def describe_roi(name, hsv_img, bgr_img, x0, y0, x1, y1):
    roi_hsv = hsv_img[y0:y1, x0:x1]
    roi_bgr = bgr_img[y0:y1, x0:x1]
    if roi_hsv.size == 0:
        print("  [%s] EMPTY ROI" % name)
        return
    H = roi_hsv[:, :, 0]; S = roi_hsv[:, :, 1]; V = roi_hsv[:, :, 2]
    B = roi_bgr[:, :, 0]; G = roi_bgr[:, :, 1]; R = roi_bgr[:, :, 2]
    print("  [%s]  rect=(%d,%d)-(%d,%d)  N=%d" %
          (name, x0, y0, x1, y1, H.size))
    print("        H : median=%3d  mean=%3d  min=%3d  max=%3d  p10=%3d  p90=%3d"
          % (np.median(H), np.mean(H), H.min(), H.max(),
             np.percentile(H, 10), np.percentile(H, 90)))
    print("        S : median=%3d  mean=%3d  min=%3d  max=%3d  p10=%3d  p90=%3d"
          % (np.median(S), np.mean(S), S.min(), S.max(),
             np.percentile(S, 10), np.percentile(S, 90)))
    print("        V : median=%3d  mean=%3d  min=%3d  max=%3d  p10=%3d  p90=%3d"
          % (np.median(V), np.mean(V), V.min(), V.max(),
             np.percentile(V, 10), np.percentile(V, 90)))
    print("        BGR median = (%3d, %3d, %3d)" %
          (np.median(B), np.median(G), np.median(R)))


def main():
    rospy.init_node('hsv_inspector', anonymous=True)
    topic = rospy.get_param('~image_in', '/csi_cam_0/image_raw')
    roi_y0 = int(rospy.get_param('~roi_y0', 360))
    roi_y1 = int(rospy.get_param('~roi_y1', 460))

    print("[hsv_inspector] waiting for one msg on %s ..." % topic)
    msg = rospy.wait_for_message(topic, Image, timeout=10.0)
    print("[hsv_inspector] got %dx%d encoding=%s" %
          (msg.width, msg.height, msg.encoding))

    bgr = imgmsg_to_cv2(msg)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = bgr.shape[:2]

    # clip ROI to image
    y0 = max(0, min(h - 1, roi_y0))
    y1 = max(0, min(h, roi_y1))

    print("\n[hsv_inspector] full-frame HSV percentiles:")
    H = hsv[:, :, 0]; S = hsv[:, :, 1]; V = hsv[:, :, 2]
    print("  H p10/50/90 = %3d / %3d / %3d   (also check wrap: H>150 frac=%.3f)"
          % (np.percentile(H, 10), np.percentile(H, 50), np.percentile(H, 90),
             float((H > 150).sum()) / H.size))
    print("  S p10/50/90 = %3d / %3d / %3d"
          % (np.percentile(S, 10), np.percentile(S, 50), np.percentile(S, 90)))
    print("  V p10/50/90 = %3d / %3d / %3d"
          % (np.percentile(V, 10), np.percentile(V, 50), np.percentile(V, 90)))

    print("\n[hsv_inspector] ROIs (move car so a roi covers an orange lane):")
    # left lane region (assuming orange is near bottom corners)
    describe_roi('bottom-LEFT',   hsv, bgr, int(w * 0.05), y0, int(w * 0.25), y1)
    describe_roi('bottom-MIDDLE', hsv, bgr, int(w * 0.40), y0, int(w * 0.60), y1)
    describe_roi('bottom-RIGHT',  hsv, bgr, int(w * 0.75), y0, int(w * 0.95), y1)

    # save the frame so you can eyedrop the actual lane pixels offline
    out_path = '/tmp/hsv_inspector_dump.png'
    annot = bgr.copy()
    cv2.rectangle(annot, (int(w * 0.05), y0), (int(w * 0.25), y1),
                  (0, 255, 0), 2)
    cv2.rectangle(annot, (int(w * 0.40), y0), (int(w * 0.60), y1),
                  (255, 255, 0), 2)
    cv2.rectangle(annot, (int(w * 0.75), y0), (int(w * 0.95), y1),
                  (0, 0, 255), 2)
    cv2.imwrite(out_path, annot)
    print("\n[hsv_inspector] frame with ROI overlays -> %s" % out_path)
    print("[hsv_inspector] interpret:")
    print("  * if bottom-LEFT and bottom-RIGHT H median ~ 0..30  -> ORANGE,")
    print("    set h_min/h_max to that band ± 5.")
    print("  * if H median ~ 150..179               -> hue WRAP-AROUND,")
    print("    use h_min=170, h_max=20  (our code handles wrap).")
    print("  * if S median < 40                     -> almost white,")
    print("    your s_min must be < that; check that lighting is OK.")
    print("  * if V median > 220 AND S < 60         -> our white-rejection")
    print("    is killing it; raise white_v_min to 255.")


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSException as e:
        print("[hsv_inspector] timeout/no msg: %s" % e)
