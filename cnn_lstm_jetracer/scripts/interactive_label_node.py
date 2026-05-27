#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
interactive_label_node.py — ROS replacement for the JetRacer
``interactive_regression.ipynb`` clickable-image data collector.

The original notebook showed the live 224x224 camera frame in a Jupyter
``ClickableImageWidget``; every time you clicked the ideal apex / look-ahead
point it called ``XYDataset.save_entry(category, camera.value, x, y)`` which
wrote the frame as::

    <root>/<category>/<x>_<y>_<uuid>.jpg

with (x, y) the click pixel coordinates inside the 224x224 frame. This node
reproduces that behaviour **exactly** outside Jupyter using an OpenCV HighGUI
window + mouse callback, so you collect ResNet training data in ROS the same
way the notebook does. Files written here are byte-for-byte loadable by
``XYDatasetCompat`` / ``train_cnn_lstm.py`` and by the original notebook's
``XYDataset``.

Controls
--------
  left-click            save current frame, labelled with the clicked apex
  c                     cycle to next category
  u                     undo (delete the last saved frame)
  g                     toggle a center reference grid
  q / ESC               quit

The on-screen overlay shows the active category, per-category count, total
count, and the last saved filename — mirroring the notebook's count widget.

Requirements
------------
A display is needed for the OpenCV window (HDMI monitor on the Jetson, or
an X / VNC session). If you are fully headless, use ``data_collect_node.py``
instead (Point-topic / rosbag-replay labelling).

Params (~)
  image_in          /csi_cam_0/image_raw   camera topic to label
  use_camera_topic  true   if false, open the CSI camera directly (gstreamer)
  sensor_id         0      (only when use_camera_topic:=false)
  cap_w / cap_h     640/480 capture size (only when opening camera directly)
  flip_method       0      gstreamer flip (only when opening camera directly)
  root              ~/cnn_lstm_jetracer/data/road_following
  categories        ['apex']     notebook's CATEGORIES for the road_following task
  save_size         224    saved frame is resized to this (network input size)
  display_scale     2.0    window is save_size*scale px for easier clicking
  prepend_timestamp false  if true save <ts>_<x>_<y>_<uuid>.jpg (CNN-LSTM seq)
"""
from __future__ import absolute_import, division, print_function

import os
import sys
import uuid
import threading

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Image

try:
    from cnn_lstm_jetracer.utils import imgmsg_to_cv2
except Exception:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from cnn_lstm_jetracer.utils import imgmsg_to_cv2


def gstreamer_pipeline(sensor_id=0, w=640, h=480, fps=30, flip=0):
    return (
        "nvarguscamerasrc sensor-id={sid} ! "
        "video/x-raw(memory:NVMM), width=(int){w}, height=(int){h}, "
        "framerate=(fraction){fps}/1 ! "
        "nvvidconv flip-method={flip} ! "
        "video/x-raw, width=(int){w}, height=(int){h}, format=(string)BGRx ! "
        "videoconvert ! video/x-raw, format=(string)BGR ! "
        "appsink drop=1 max-buffers=1"
    ).format(sid=sensor_id, w=w, h=h, fps=fps, flip=flip)


class InteractiveLabeler(object):
    WIN = "interactive_label (click apex | c=category u=undo g=grid q=quit)"

    def __init__(self):
        rospy.init_node('interactive_label_node', anonymous=False)

        self.root = os.path.expanduser(
            rospy.get_param('~root', '~/cnn_lstm_jetracer/data/road_following'))
        cats = rospy.get_param('~categories', ['apex'])
        if isinstance(cats, str):
            cats = [c.strip() for c in cats.split(',') if c.strip()]
        self.categories = list(cats) if cats else ['apex']
        self.cat_idx    = 0
        self.save_size  = int(rospy.get_param('~save_size', 224))
        self.scale      = float(rospy.get_param('~display_scale', 2.0))
        self.prepend_ts = bool(rospy.get_param('~prepend_timestamp', False))
        self.use_topic  = bool(rospy.get_param('~use_camera_topic', True))

        for c in self.categories:
            os.makedirs(os.path.join(self.root, c), exist_ok=True)

        self._frame   = None       # (bgr_savesize, stamp)
        self._lock    = threading.Lock()
        self._counts  = {c: self._count_existing(c) for c in self.categories}
        self._last_saved = None    # path of last saved file (for undo)
        self._last_click = None    # (dx, dy) display coords for marker
        self._show_grid  = False

        if self.use_topic:
            topic = rospy.get_param('~image_in', '/csi_cam_0/image_raw')
            rospy.Subscriber(topic, Image, self._image_cb, queue_size=1,
                             buff_size=2 ** 24)
            self._cap = None
            rospy.loginfo("[label] reading camera topic %s", topic)
        else:
            sid = int(rospy.get_param('~sensor_id', 0))
            w   = int(rospy.get_param('~cap_w', 640))
            h   = int(rospy.get_param('~cap_h', 480))
            flip = int(rospy.get_param('~flip_method', 0))
            pipe = gstreamer_pipeline(sid, w, h, 30, flip)
            rospy.loginfo("[label] opening CSI camera directly:\n%s", pipe)
            self._cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
            if not self._cap.isOpened():
                rospy.logfatal("[label] CSI open failed. Try "
                               "`sudo systemctl restart nvargus-daemon` or "
                               "use use_camera_topic:=true.")
                raise SystemExit(1)

        rospy.loginfo("[label] saving to %s  categories=%s",
                      self.root, self.categories)

    # ---- existing-count bootstrap -----------------------------------------
    def _count_existing(self, cat):
        d = os.path.join(self.root, cat)
        if not os.path.isdir(d):
            return 0
        return len([f for f in os.listdir(d) if f.lower().endswith('.jpg')])

    # ---- camera ingestion --------------------------------------------------
    def _store(self, bgr, stamp):
        if bgr.shape[0] != self.save_size or bgr.shape[1] != self.save_size:
            bgr = cv2.resize(bgr, (self.save_size, self.save_size),
                             interpolation=cv2.INTER_AREA)
        with self._lock:
            self._frame = (bgr, stamp)

    def _image_cb(self, msg):
        try:
            bgr = imgmsg_to_cv2(msg)
        except Exception as e:
            rospy.logwarn_throttle(2.0, "[label] decode failed: %s", str(e))
            return
        self._store(bgr, msg.header.stamp.to_sec())

    # ---- mouse callback (the "click" of interactive_regression) -----------
    def _on_mouse(self, event, mx, my, flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        with self._lock:
            if self._frame is None:
                rospy.logwarn_throttle(2.0, "[label] no frame yet")
                return
            bgr, stamp = self._frame
            bgr = bgr.copy()
        # display -> save-frame pixel coords
        x = int(round(mx / self.scale))
        y = int(round(my / self.scale))
        x = int(np.clip(x, 0, self.save_size - 1))
        y = int(np.clip(y, 0, self.save_size - 1))
        self._last_click = (int(mx), int(my))
        self._save(bgr, x, y, stamp)

    def _save(self, bgr, x, y, stamp):
        cat = self.categories[self.cat_idx]
        cat_dir = os.path.join(self.root, cat)
        os.makedirs(cat_dir, exist_ok=True)
        uid = uuid.uuid1().hex
        if self.prepend_ts:
            fname = "%010.6f_%d_%d_%s.jpg" % (float(stamp), x, y, uid)
        else:
            # exact JetCam / interactive_regression layout
            fname = "%d_%d_%s.jpg" % (x, y, uid)
        path = os.path.join(cat_dir, fname)
        if cv2.imwrite(path, bgr):
            self._counts[cat] = self._counts.get(cat, 0) + 1
            self._last_saved = path
            rospy.loginfo("[label] +1 [%s] (%d,%d) -> %s  (count=%d)",
                          cat, x, y, fname, self._counts[cat])
        else:
            rospy.logwarn("[label] imwrite failed: %s", path)

    def _undo(self):
        if self._last_saved and os.path.isfile(self._last_saved):
            cat = self.categories[self.cat_idx]
            try:
                os.remove(self._last_saved)
                self._counts[cat] = max(0, self._counts.get(cat, 1) - 1)
                rospy.loginfo("[label] undo -> removed %s (count=%d)",
                              os.path.basename(self._last_saved),
                              self._counts[cat])
            except OSError as e:
                rospy.logwarn("[label] undo failed: %s", str(e))
            self._last_saved = None
        else:
            rospy.loginfo("[label] nothing to undo")

    # ---- display -----------------------------------------------------------
    def _render(self, bgr):
        disp = cv2.resize(
            bgr, (int(self.save_size * self.scale),
                  int(self.save_size * self.scale)),
            interpolation=cv2.INTER_NEAREST)
        h, w = disp.shape[:2]
        if self._show_grid:
            cv2.line(disp, (w // 2, 0), (w // 2, h), (80, 80, 80), 1)
            cv2.line(disp, (0, h // 2), (w, h // 2), (80, 80, 80), 1)
        if self._last_click is not None:
            cv2.circle(disp, self._last_click, 8, (0, 255, 0), 2)
            cv2.circle(disp, self._last_click, 2, (0, 255, 0), -1)
        cat = self.categories[self.cat_idx]
        total = sum(self._counts.values())
        cv2.rectangle(disp, (0, 0), (w, 46), (0, 0, 0), -1)
        cv2.putText(disp, "cat:%s  this:%d  total:%d" % (
            cat, self._counts.get(cat, 0), total),
            (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(disp, "click=save  c=cat  u=undo  g=grid  q=quit",
                    (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (200, 200, 200), 1)
        return disp

    def spin(self):
        try:
            cv2.namedWindow(self.WIN, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(self.WIN, self._on_mouse)
        except cv2.error as e:
            rospy.logfatal(
                "[label] cannot open a GUI window (%s). A display is "
                "required. Use an HDMI monitor / VNC, or fall back to "
                "data_collect_node.py for headless labelling.", str(e))
            return

        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self._cap is not None:
                ok, frame = self._cap.read()
                if ok:
                    self._store(frame, rospy.Time.now().to_sec())
            with self._lock:
                frame = None if self._frame is None else self._frame[0].copy()
            if frame is not None:
                cv2.imshow(self.WIN, self._render(frame))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('c'):
                self.cat_idx = (self.cat_idx + 1) % len(self.categories)
                rospy.loginfo("[label] category -> %s",
                              self.categories[self.cat_idx])
            elif key == ord('u'):
                self._undo()
            elif key == ord('g'):
                self._show_grid = not self._show_grid
            try:
                rate.sleep()
            except rospy.ROSInterruptException:
                break

        if self._cap is not None:
            self._cap.release()
        cv2.destroyAllWindows()
        rospy.loginfo("[label] done. totals: %s", self._counts)


def main():
    try:
        InteractiveLabeler().spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
