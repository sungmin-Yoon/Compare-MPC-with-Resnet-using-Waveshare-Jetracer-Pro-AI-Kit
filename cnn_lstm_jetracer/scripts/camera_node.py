#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
camera_node.py  (rebuild v0.2.0)

CSI camera (IMX219 etc.) publisher for when jetracer's gscam launch is not
available. Publishes /csi_cam_0/image_raw (sensor_msgs/Image, bgr8).

Params (~)
  width            640
  height           480
  fps              30
  flip_method      0     (0=none, 2=180°, 4=vflip, 6=hflip)
  sensor_id        0
  topic            /csi_cam_0/image_raw
"""
import rospy
import cv2
import subprocess
from sensor_msgs.msg import Image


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


def numpy_to_imgmsg(frame, stamp):
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = 'camera_link'
    msg.height, msg.width = frame.shape[:2]
    msg.encoding = 'bgr8'
    msg.step = msg.width * 3
    msg.data = frame.tobytes()
    return msg


def main():
    rospy.init_node('camera_node', anonymous=False)

    width     = int(rospy.get_param('~width',  640))
    height    = int(rospy.get_param('~height', 480))
    fps       = int(rospy.get_param('~fps',    30))
    flip      = int(rospy.get_param('~flip_method', 0))
    sensor_id = int(rospy.get_param('~sensor_id',   0))
    topic     = rospy.get_param('~topic', '/csi_cam_0/image_raw')

    pub = rospy.Publisher(topic, Image, queue_size=1)

    pipeline = gstreamer_pipeline(sensor_id, width, height, fps, flip)
    rospy.loginfo("[camera] pipeline:\n%s", pipeline)

    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        rospy.logerr("[camera] CSI open failed -> restart nvargus-daemon and retry")
        try:
            subprocess.call(['sudo', 'systemctl', 'restart', 'nvargus-daemon'])
        except Exception:
            pass
        rospy.sleep(2.0)
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            rospy.logfatal("[camera] CSI open failed twice. exit.")
            return

    rate = rospy.Rate(fps)
    rospy.loginfo("[camera] publishing %s @ %dHz", topic, fps)
    while not rospy.is_shutdown():
        ok, frame = cap.read()
        if not ok:
            rospy.logwarn_throttle(2.0, "[camera] read failed; retry pipeline")
            cap.release()
            rospy.sleep(0.5)
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            continue
        pub.publish(numpy_to_imgmsg(frame, rospy.Time.now()))
        rate.sleep()
    cap.release()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
