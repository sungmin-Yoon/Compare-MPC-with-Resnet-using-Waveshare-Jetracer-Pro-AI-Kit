#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_collect_node.py — additional-training data collector.

The original GitHub repo used an interactive Jupyter notebook
(`interactive_regression.ipynb`) to click on the camera frame and record
the apex (x, y). In a ROS environment we replace that with two methods:

 1. **rosbag-replay** (offline):
    you previously recorded a bag of /csi_cam_0/image_raw while
    teleoperating; replay it and use this node + an image viewer with
    crosshair to label every Nth frame.

 2. **live labelling via /jetracer/labelled** (online):
    publish a `geometry_msgs/Point` with (x_px, y_px) for each saved frame
    from any GUI you like (rqt_image_view + a small plugin, foxglove,
    or the included keyboard-driven helper). The node listens to this
    topic and saves the matching image with the standard XYDataset
    filename layout used by train_cnn_lstm.py.

 3. **manual snap** (fallback):
    when no label topic is connected, press SPACE in the terminal where
    this node runs and the current frame is saved with x=center, y=middle
    (then re-labelled later by hand). Useful to bulk-collect frames first
    and label them afterwards in an offline tool.

Filename convention
-------------------
    <root>/<category>/<ts>_<xpx>_<ypx>_<uuid>.jpg

`ts` is the ROS message timestamp (s.us). Prepending the timestamp makes
SequenceXYDataset's chronological ordering trivially correct.
"""
from __future__ import absolute_import, division, print_function

import os
import sys
import time
import uuid
import threading

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point
from std_msgs.msg import String

try:
    from cnn_lstm_jetracer.utils import imgmsg_to_cv2
except Exception:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from cnn_lstm_jetracer.utils import imgmsg_to_cv2


class DataCollector(object):
    def __init__(self):
        rospy.init_node('data_collect_node', anonymous=False)

        self.root      = os.path.expanduser(
            rospy.get_param('~root', '~/cnn_lstm_jetracer/data/road_following'))
        self.category  = rospy.get_param('~category', 'apex')
        self.image_in  = rospy.get_param('~image_in', '/csi_cam_0/image_raw')
        self.label_in  = rospy.get_param('~label_in', '/jetracer/labelled')
        self.save_size = int(rospy.get_param('~save_size', 224))
        self.skip      = max(1, int(rospy.get_param('~save_every_n', 1)))

        self._frame    = None
        self._lock     = threading.Lock()
        self._count    = 0
        self._frame_id = 0

        self._cat_dir  = os.path.join(self.root, self.category)
        os.makedirs(self._cat_dir, exist_ok=True)
        rospy.loginfo("[collect] saving to %s", self._cat_dir)

        rospy.Subscriber(self.image_in, Image, self._image_cb, queue_size=1,
                         buff_size=2 ** 24)
        rospy.Subscriber(self.label_in, Point, self._label_cb, queue_size=10)
        rospy.Subscriber('/jetracer/collect_cmd', String, self._cmd_cb,
                         queue_size=4)

        rospy.loginfo("[collect] ready. image_in=%s label_in=%s",
                      self.image_in, self.label_in)
        rospy.loginfo("[collect] Publish a geometry_msgs/Point on %s "
                      "to save a labelled frame.", self.label_in)
        rospy.loginfo("[collect] Publish String 'snap' on /jetracer/collect_cmd "
                      "to save unlabelled (center).")

    def _image_cb(self, msg):
        try:
            bgr = imgmsg_to_cv2(msg)
        except Exception as e:
            rospy.logwarn_throttle(2.0, "[collect] decode failed: %s", str(e))
            return
        self._frame_id += 1
        if self._frame_id % self.skip != 0:
            return
        with self._lock:
            self._frame = (bgr, msg.header.stamp.to_sec())

    def _label_cb(self, point_msg):
        """The label topic carries (x_px, y_px) for the CURRENT frame."""
        with self._lock:
            if self._frame is None:
                rospy.logwarn_throttle(2.0,
                    "[collect] label received but no frame yet")
                return
            bgr, ts = self._frame
        h, w = bgr.shape[:2]
        x_px = int(np.clip(point_msg.x, 0, w - 1))
        y_px = int(np.clip(point_msg.y, 0, h - 1))
        self._save(bgr, x_px, y_px, ts)

    def _cmd_cb(self, msg):
        cmd = (msg.data or '').strip().lower()
        if cmd == 'snap':
            with self._lock:
                if self._frame is None:
                    return
                bgr, ts = self._frame
            h, w = bgr.shape[:2]
            self._save(bgr, w // 2, h // 2, ts)
        elif cmd == 'flush':
            rospy.loginfo("[collect] flushed; saved %d total", self._count)

    def _save(self, bgr, x_px, y_px, ts):
        # save at save_size (matches interactive_regression notebook's 224px)
        if self.save_size and bgr.shape[0] != self.save_size:
            scale_x = self.save_size / float(bgr.shape[1])
            scale_y = self.save_size / float(bgr.shape[0])
            bgr = cv2.resize(bgr, (self.save_size, self.save_size),
                             interpolation=cv2.INTER_AREA)
            x_px = int(round(x_px * scale_x))
            y_px = int(round(y_px * scale_y))
        uid = uuid.uuid4().hex[:8]
        fname = "%010.6f_%d_%d_%s.jpg" % (float(ts), x_px, y_px, uid)
        path  = os.path.join(self._cat_dir, fname)
        ok = cv2.imwrite(path, bgr)
        if ok:
            self._count += 1
            rospy.loginfo_throttle(0.5,
                "[collect] +1 -> %s (total=%d)", fname, self._count)
        else:
            rospy.logwarn("[collect] imwrite failed: %s", path)

    def spin(self):
        rospy.spin()


def main():
    try:
        DataCollector().spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
