#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
teleop_node.py  (rebuild v0.2.0)

Keyboard remote control to publish /jetracer/cmd directly.
Used as a standalone hardware sanity check (camera/lane pipeline NOT needed).

Key map
-------
  w / s  : throttle  ± 0.05
  a / d  : steer     ∓ 0.05  ('a' = LEFT  = -steer, 'd' = RIGHT = +steer)
  space  : center (throttle = 0, steer = 0)
  r      : reverse-arm sequence (publish 0 → 0 → throttle)
  k      : ESC kick test  (publish throttle = 0.10 for 1 second)
  q      : quit
"""
import sys
import tty
import termios
import select
import rospy
import numpy as np
from std_msgs.msg import Float32MultiArray


def get_key(timeout=0.1):
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        rlist, _, _ = select.select([sys.stdin], [], [], timeout)
        return sys.stdin.read(1) if rlist else ''
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def publish(pub, steer, throttle):
    msg = Float32MultiArray()
    msg.data = [float(steer), float(throttle)]
    pub.publish(msg)


def main():
    rospy.init_node('teleop_node', anonymous=False)
    pub = rospy.Publisher('/jetracer/cmd', Float32MultiArray, queue_size=1)
    rospy.loginfo("teleop  w/s=throttle  a/d=steer  space=center  k=kicktest  q=quit")

    throttle = 0.0
    steer    = 0.0
    rate = rospy.Rate(20)
    try:
        while not rospy.is_shutdown():
            k = get_key(0.05)
            if k == 'w':
                throttle = min(1.0, throttle + 0.05)
            elif k == 's':
                throttle = max(0.0, throttle - 0.05)
            elif k == 'a':
                steer = max(-1.0, steer - 0.05)
            elif k == 'd':
                steer = min(1.0, steer + 0.05)
            elif k == ' ':
                throttle, steer = 0.0, 0.0
            elif k == 'k':
                # ESC kick test: publish 0 first to reset, then 0.10
                publish(pub, 0.0, 0.0)
                rospy.sleep(0.3)
                for _ in range(20):       # 1 s @ 20Hz
                    publish(pub, 0.0, 0.10)
                    rospy.sleep(0.05)
                publish(pub, 0.0, 0.0)
                throttle = 0.0
            elif k == 'q':
                break

            publish(pub, steer, throttle)
            sys.stdout.write("\rsteer=%+.2f throttle=%.2f   " % (steer, throttle))
            sys.stdout.flush()
            rate.sleep()
    finally:
        publish(pub, 0.0, 0.0)
        print("\nteleop exit, sent STOP.")


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
