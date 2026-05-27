#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
jetracer_driver.py  (rebuild v0.3.0 — stock-NvidiaRacecar calibration)

Subscribe   /jetracer/cmd  [steer_norm (-1..1), throttle_cmd (-1..1)]
Writes      car.steering, car.throttle   via jetracer.nvidia_racecar.NvidiaRacecar

I2C (condition 4)
-----------------
NvidiaRacecar drives BOTH actuators through a SINGLE PCA9685 ServoKit at
i2c address 0x40:
    channel 0 -> steering servo      servo_pwm  = steering * steering_gain + steering_offset
    channel 1 -> drive ESC           esc_pwm    = throttle * throttle_gain
So there is exactly one I2C device (0x40) on bus 1.  Verify with:
    sudo i2cdetect -y -r 1        # expect 0x40 (and 0x70 all-call) present

Calibration (condition 5 — VERIFIED-GOOD operating point)
---------------------------------------------------------
The user verified on hardware that the STOCK road_following.ipynb path works
with NO drive-motor dead-band:
    car.throttle      = 0.15           (cruise)
    car.throttle_gain = 0.8            -> ESC PWM = 0.15 * 0.8 = 0.12  (rolls fine)
    "steering gain 1.5 / steering bias 0"  -> the road_following STEERING_GAIN /
                                              STEERING_BIAS that the CONTROL node
                                              applies to the model output, NOT the
                                              NvidiaRacecar trait.
    car.steering_gain   = -0.65        (NVIDIA/Waveshare stock; confirmed by the
                                         wiki: print(car.steering_gain) -> -0.65)
    car.steering_offset =  0.0

Because the verified point has NO dead-band, this driver writes the throttle
command STRAIGHT THROUGH (PWM = throttle_cmd * throttle_gain, the native
NvidiaRacecar behaviour).  The dead-band / kick-start compensation from the
previous version is kept but DISABLED by default (`use_deadband:=false`);
turn it on only if YOUR ESC actually stalls at low PWM.

Both control nodes (mpc_control_node, cnnlstm_inference_node) therefore publish
`throttle_cmd` already in car.throttle units (cruise ~0.15), so the same 0.15
that road_following.ipynb used flows unchanged to the ESC.

A 50 Hz internal "tick" timer owns every write to the motor:
  * the /jetracer/cmd callback only updates the targets;
  * the tick applies an optional throttle slew-rate limit, the optional
    kick window, and the cmd-timeout STOP.
This keeps rospy.sleep() out of the subscriber callback (which would back up
the ROS queue).
"""
import os
import sys
import rospy
import numpy as np
from std_msgs.msg import Float32MultiArray

# look for the NVIDIA/Waveshare jetracer python package in common locations
_JETRACER_PATHS = [
    '/home/jetson/jetracer',
    '/home/jetson/projects/jetracer',
    os.path.expanduser('~/jetracer'),
]
for _p in _JETRACER_PATHS:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from jetracer.nvidia_racecar import NvidiaRacecar
except ImportError as e:
    print("[FATAL] jetracer.nvidia_racecar import failed: %s" % str(e))
    print("        -> the Waveshare pre-built image ships it at ~/jetracer")
    print("        -> or: git clone https://github.com/NVIDIA-AI-IOT/jetracer ~/jetracer")
    print("           cd ~/jetracer && git checkout ws/pro && sudo python3 setup.py install")
    raise


# ============================================================================
#  defaults (all overridable via rosparam ~<name>)
# ============================================================================
DEFAULTS = {
    # --- NvidiaRacecar internal gains (STOCK, condition 5) -----------------
    'throttle_gain':    0.8,    # VERIFIED. esc_pwm = throttle_cmd * 0.8
    'steering_gain':   -0.65,   # NVIDIA/Waveshare stock (wiki-confirmed)
    'steering_offset':  0.0,    # left-right trim of the servo center

    # --- throttle pass-through limits (in car.throttle units, NOT PWM) -----
    'max_throttle':     0.30,   # hard safety ceiling on |car.throttle|
    'reverse_lockout':  True,   # ignore negative throttle (ESC reverse needs a
                                # special arming sequence; lock it out for safety)
    'idle_zero_eps':    0.01,   # |throttle_cmd| below this -> exact 0
    'thr_slew':         0.05,   # max |d(car.throttle)|/tick (rate limit)

    # --- OPTIONAL dead-band / kick compensation (OFF by default) -----------
    #   Only enable if your specific ESC actually stalls at low PWM.
    #   When use_deadband=true, throttle_cmd in (idle_zero_eps, 1] is remapped
    #   from [deadband_thr, max_throttle] and a brief kick breaks static
    #   friction on the 0 -> >0 transition.
    'use_deadband':     False,
    'deadband_thr':     0.13,   # car.throttle where the motor BARELY rotates
    'kick_thr':         0.20,   # car.throttle kick on first start
    'kick_ms':          80,     # kick duration (ms)

    # --- steering shaping --------------------------------------------------
    'steer_scale':      1.0,    # multiplier on steer_norm before clip
    'steer_max':        1.0,    # |car.steering| ceiling after scale
    'steer_invert':     False,  # flip sign if the car physically steers the
                                # wrong way during the teleop bench test

    # --- safety / timing ---------------------------------------------------
    'cmd_timeout_sec':  0.5,    # publish STOP if no cmd for this long
    'apply_rate_hz':    50.0,
}


class JetracerDriver(object):
    def __init__(self):
        rospy.init_node('jetracer_driver', anonymous=False)
        self.cfg = {k: rospy.get_param('~' + k, v) for k, v in DEFAULTS.items()}

        rospy.loginfo(
            "[driver] gains: thr_gain=%.2f st_gain=%.2f st_off=%+.3f | "
            "max_thr=%.2f slew=%.3f rev_lock=%s | deadband=%s(thr=%.2f kick=%.2f/%dms) | "
            "steer(scale=%.2f max=%.2f invert=%s)",
            self.cfg['throttle_gain'], self.cfg['steering_gain'],
            self.cfg['steering_offset'],
            self.cfg['max_throttle'], self.cfg['thr_slew'],
            bool(self.cfg['reverse_lockout']),
            bool(self.cfg['use_deadband']), self.cfg['deadband_thr'],
            self.cfg['kick_thr'], int(self.cfg['kick_ms']),
            self.cfg['steer_scale'], self.cfg['steer_max'],
            bool(self.cfg['steer_invert']))

        try:
            self.car = NvidiaRacecar()
            self.car.throttle_gain   = float(self.cfg['throttle_gain'])
            self.car.steering_gain   = float(self.cfg['steering_gain'])
            self.car.steering_offset = float(self.cfg['steering_offset'])
            self.car.throttle = 0.0
            self.car.steering = 0.0
            rospy.loginfo("[driver] NvidiaRacecar ready (single PCA9685 @ 0x40, "
                          "ch0=steer ch1=throttle).")
        except Exception as e:
            rospy.logerr("[driver] NvidiaRacecar init failed: %s", str(e))
            rospy.logerr("        -> sudo i2cdetect -y -r 1   (expect 0x40)")
            sys.exit(1)

        # targets the tick applies
        self._target_thr   = 0.0
        self._target_steer = 0.0
        self._applied_thr  = 0.0
        self._kick_until   = rospy.Time(0)
        self._last_cmd_t   = rospy.Time.now()

        rospy.Subscriber('/jetracer/cmd', Float32MultiArray,
                         self._cmd_cb, queue_size=1)

        period = 1.0 / max(float(self.cfg['apply_rate_hz']), 1.0)
        rospy.Timer(rospy.Duration(period), self._tick)
        rospy.on_shutdown(self._shutdown)
        rospy.loginfo("[driver] subscribed /jetracer/cmd @ %.0f Hz apply",
                      float(self.cfg['apply_rate_hz']))

    # ---- mapping helpers ---------------------------------------------------
    def _map_throttle(self, cmd):
        """throttle_cmd (in car.throttle units) -> the value written to
        car.throttle.  Default = identity (stock pass-through, condition 5).
        Optional dead-band remap when use_deadband=true."""
        c = float(cmd)
        # reverse lockout
        if bool(self.cfg['reverse_lockout']) and c < 0.0:
            c = 0.0
        if abs(c) < float(self.cfg['idle_zero_eps']):
            return 0.0
        top = float(self.cfg['max_throttle'])
        if not bool(self.cfg['use_deadband']):
            return float(np.clip(c, -top, top))      # STOCK pass-through
        # dead-band compensation (opt-in)
        c = float(np.clip(c, 0.0, 1.0))
        deadband = float(self.cfg['deadband_thr'])
        return deadband + c * (top - deadband)

    def _map_steer(self, steer_norm):
        s = float(steer_norm) * float(self.cfg['steer_scale'])
        if bool(self.cfg['steer_invert']):
            s = -s
        m = float(self.cfg['steer_max'])
        return float(np.clip(s, -m, m))

    # ---- subscriber: update targets only -----------------------------------
    def _cmd_cb(self, msg):
        if len(msg.data) < 2:
            rospy.logwarn_throttle(2.0,
                "[driver] /jetracer/cmd needs [steer_norm, throttle_cmd]")
            return
        target_thr   = self._map_throttle(msg.data[1])
        target_steer = self._map_steer(msg.data[0])

        # arm kick window on a 0 -> >0 transition (only if dead-band enabled)
        if bool(self.cfg['use_deadband']) and \
                self._applied_thr <= 1e-3 and target_thr > 1e-3:
            self._kick_until = rospy.Time.now() + rospy.Duration(
                float(self.cfg['kick_ms']) / 1000.0)

        self._target_thr   = target_thr
        self._target_steer = target_steer
        self._last_cmd_t   = rospy.Time.now()

    # ---- 50 Hz apply tick (the ONLY place we write to the motor) -----------
    def _tick(self, event):
        now = rospy.Time.now()

        # cmd timeout -> STOP
        if (now - self._last_cmd_t).to_sec() > float(self.cfg['cmd_timeout_sec']):
            if self._applied_thr > 0.0:
                rospy.logwarn_throttle(2.0, "[driver] no cmd %.2fs -> STOP",
                                       (now - self._last_cmd_t).to_sec())
            self._write(0.0, 0.0)
            self._applied_thr = 0.0
            return

        target = self._target_thr
        # optional kick overrides the slew limit briefly
        if bool(self.cfg['use_deadband']) and now < self._kick_until \
                and target > 1e-3:
            target = max(target, float(self.cfg['kick_thr']))
            self._write(target, self._target_steer)
            self._applied_thr = target
            return

        # throttle slew-rate limit (smooth ESC, avoid current spikes)
        slew = float(self.cfg['thr_slew'])
        delta = target - self._applied_thr
        if delta >  slew: target = self._applied_thr + slew
        if delta < -slew: target = self._applied_thr - slew

        self._write(target, self._target_steer)
        self._applied_thr = target

    def _write(self, throttle_cmd, steer_norm):
        try:
            # NvidiaRacecar clips both to [-1,1] internally; clip again to be safe
            self.car.throttle = float(np.clip(throttle_cmd, -1.0, 1.0))
            self.car.steering = float(np.clip(steer_norm,   -1.0, 1.0))
        except Exception as e:
            rospy.logerr_throttle(1.0, "[driver] I2C write failed: %s", str(e))

    def _shutdown(self):
        rospy.loginfo("[driver] shutdown -> STOP")
        try:
            self.car.throttle = 0.0
            self.car.steering = 0.0
        except Exception:
            pass

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        JetracerDriver().run()
    except rospy.ROSInterruptException:
        pass
