# -*- coding: utf-8 -*-
"""
mpc_solver.py  (rebuild v0.2.0)

Kinematic-bicycle lateral MPC + Curvature-aware throttle scheduler.

Right-positive convention:
  cte  > 0  : car biased to the RIGHT of lane center
  epsi > 0 : car heading is RIGHT of lane heading
  steer> 0  : right turn

Dynamics (constant v over horizon — v is PHYSICAL speed [m/s]):
  cte_{k+1}  = cte_k  + v * sin(epsi_k) * dt
  epsi_{k+1} = epsi_k + v / L * tan(steer_k) * dt

Key separations vs. the previous version
----------------------------------------
  - `v_mpc_ms` (PHYSICAL m/s) is used by the dynamics, NOT the throttle level.
  - `CurvatureThrottle` returns a normalized command in [0, 1] that the
    jetracer_driver maps to PWM with deadband / kickstart calibration.
  - L-BFGS-B is wrapped with an analytical first guess + a robust fallback
    (when SciPy is missing OR the optimizer fails the cost is non-finite).
"""
from __future__ import absolute_import, division, print_function
import numpy as np

try:
    from scipy.optimize import minimize
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# ============================================================================
#  Lateral MPC
# ============================================================================
class LateralMPC(object):
    def __init__(self,
                 horizon=8, dt=0.10,
                 wheelbase=0.165, max_steer=0.52,
                 Q_cte=25.0, Q_epsi=12.0,
                 R_steer=1.5, R_dsteer=20.0,
                 Qf_cte=50.0, Qf_epsi=25.0,
                 max_iter=25, ftol=1e-4):
        # wheelbase L [m]: front-axle to rear-axle distance.  The JetRacer Pro
        # uses an Ackermann RC chassis (~1/10 class); 0.165 m is a good default
        # but MEASURE YOURS with a ruler (axle-center to axle-center) and set
        # it via rosparam — L is the dominant kinematic parameter.
        # max_steer [rad]: physical full-lock road-wheel angle (~0.52 rad = 30°);
        # measure by turning the wheels to full lock and reading the angle.
        self.set_params(horizon=horizon, dt=dt,
                        wheelbase=wheelbase, max_steer=max_steer,
                        Q_cte=Q_cte, Q_epsi=Q_epsi,
                        R_steer=R_steer, R_dsteer=R_dsteer,
                        Qf_cte=Qf_cte, Qf_epsi=Qf_epsi,
                        max_iter=max_iter, ftol=ftol)
        self._u_prev = np.zeros(int(self.horizon), dtype=np.float64)
        self._last_steer_applied = 0.0

    def set_params(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        # ensure warm-start buffer has the right length
        if hasattr(self, '_u_prev'):
            n = int(self.horizon)
            if self._u_prev.shape[0] != n:
                new_u = np.zeros(n, dtype=np.float64)
                m = min(n, self._u_prev.shape[0])
                new_u[:m] = self._u_prev[:m]
                self._u_prev = new_u

    # ---- dynamics rollout ------------------------------------------------
    def _rollout(self, u, cte0, epsi0, v):
        N = u.shape[0]
        dt = float(self.dt)
        L  = float(self.wheelbase)
        v_eff = max(float(v), 0.05)            # avoid div-by-zero
        max_st = float(self.max_steer)

        ctes  = np.empty(N + 1, dtype=np.float64)
        epsis = np.empty(N + 1, dtype=np.float64)
        ctes[0]  = cte0
        epsis[0] = epsi0
        for k in range(N):
            s = float(np.clip(u[k], -max_st, max_st))
            ctes[k + 1]  = ctes[k]  + v_eff * np.sin(epsis[k]) * dt
            epsis[k + 1] = epsis[k] + v_eff / L * np.tan(s)    * dt
        return ctes, epsis

    # ---- cost ------------------------------------------------------------
    def _cost(self, u, cte0, epsi0, v, last_steer):
        ctes, epsis = self._rollout(u, cte0, epsi0, v)
        Jc  = self.Q_cte  * float(np.sum(ctes[:-1]  ** 2))
        Je  = self.Q_epsi * float(np.sum(epsis[:-1] ** 2))
        Js  = self.R_steer * float(np.sum(u ** 2))
        du = np.empty_like(u)
        du[0]  = u[0] - last_steer
        du[1:] = u[1:] - u[:-1]
        Jds = self.R_dsteer * float(np.sum(du ** 2))
        Jtf = self.Qf_cte * float(ctes[-1] ** 2) + self.Qf_epsi * float(epsis[-1] ** 2)
        return Jc + Je + Js + Jds + Jtf

    # ---- analytical first guess  (pure-pursuit-style) --------------------
    def _analytic_guess(self, cte, epsi, v):
        """
        Single-step gain-scheduled fallback. Used as warm-start and as a
        safety net if L-BFGS-B fails.
        """
        # angle that closes CTE in roughly N*dt seconds at speed v
        N = int(self.horizon)
        T = max(0.3, float(self.dt) * N)
        # desired sideways velocity to close cte: v_y_des ~ -cte / T
        v_y_des = -float(cte) / T
        v_eff = max(float(v), 0.1)
        epsi_des = float(np.arctan(v_y_des / v_eff))
        # heading correction
        e_psi = epsi_des - float(epsi)
        # bicycle steering needed to change epsi by e_psi in dt:
        # dpsi = v/L * tan(steer) * dt  ->  steer ~ atan( L * dpsi / (v*dt) )
        steer = float(np.arctan(self.wheelbase * e_psi /
                                max(v_eff * float(self.dt), 1e-3)))
        return float(np.clip(steer, -self.max_steer, self.max_steer))

    # ---- main solve ------------------------------------------------------
    def solve(self, cte, epsi, v):
        N = int(self.horizon)
        max_st = float(self.max_steer)

        # warm-start: shift previous solution one step
        u0 = np.zeros(N, dtype=np.float64)
        m = min(N, max(0, self._u_prev.shape[0] - 1))
        if m > 0:
            u0[:m] = self._u_prev[1:1 + m]
            u0[m:] = self._u_prev[-1] if self._u_prev.size > 0 else 0.0

        analytic = self._analytic_guess(cte, epsi, v)
        # blend: 60% warm-start, 40% analytic for the first step
        u0[0] = 0.6 * u0[0] + 0.4 * analytic
        u0 = np.clip(u0, -max_st, max_st)

        if not _HAS_SCIPY:
            steer = analytic
            self._u_prev = np.full(N, steer, dtype=np.float64)
            self._last_steer_applied = steer
            return steer, {'cost': float('nan'), 'iters': 0,
                           'fallback': True, 'horizon_u': self._u_prev.copy()}

        bounds = [(-max_st, max_st)] * N
        try:
            result = minimize(
                self._cost, u0,
                args=(float(cte), float(epsi), float(v),
                      float(self._last_steer_applied)),
                method='L-BFGS-B', bounds=bounds,
                options={'maxiter': int(self.max_iter),
                         'ftol':    float(self.ftol),
                         'gtol':    1e-5},
            )
            if (result.fun is not None and np.isfinite(result.fun)):
                u_opt = np.asarray(result.x, dtype=np.float64)
                iters = int(getattr(result, 'nit', 0))
                cost  = float(result.fun)
                fallback = False
            else:
                u_opt = u0.copy()
                u_opt[0] = analytic
                iters, cost, fallback = 0, float('nan'), True
        except Exception:
            u_opt = u0.copy()
            u_opt[0] = analytic
            iters, cost, fallback = 0, float('nan'), True

        steer_cmd = float(np.clip(u_opt[0], -max_st, max_st))
        self._u_prev = u_opt.copy()
        self._last_steer_applied = steer_cmd
        return steer_cmd, {
            'cost': cost, 'iters': iters,
            'fallback': fallback,
            'horizon_u': u_opt,
        }

    def reset(self):
        self._u_prev = np.zeros(int(self.horizon), dtype=np.float64)
        self._last_steer_applied = 0.0


# ============================================================================
#  Curvature-aware throttle scheduler (output is in car.throttle units)
# ============================================================================
class CurvatureThrottle(object):
    """
    Open-loop throttle scheduler.  The output of update() is a `car.throttle`
    command (NvidiaRacecar units) which the jetracer_driver writes straight
    through (esc_pwm = throttle * throttle_gain).  Condition 5: the verified
    cruise point is car.throttle ~ 0.15, so the defaults below schedule
    between v_min (sharp curve) and v_max (straight) AROUND that value.

    update() slows the car down for:
      - large steer commands  (sharp turn -> slow)
      - large absolute CTE   (off-track -> slow)
      - large lane curvature (sharp curve ahead -> slow)

    NOTE: keep v_max <= ~0.20 unless you have re-verified the ESC at higher
    PWM; 0.20 * throttle_gain(0.8) = 0.16 PWM which is already brisk on this
    chassis.  road_following.ipynb used a constant 0.15.
    """
    def __init__(self, v_max=0.17, v_min=0.12,
                 steer_pen=0.55, cte_pen=0.40, curv_pen=0.40):
        self.set_params(v_max=v_max, v_min=v_min,
                        steer_pen=steer_pen, cte_pen=cte_pen,
                        curv_pen=curv_pen)

    def set_params(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, float(v))

    def update(self, steer_cmd, cte, lane_curv, max_steer):
        ss = abs(float(steer_cmd)) / max(float(max_steer), 1e-6)
        cc = min(abs(float(cte)), 1.0)
        kk = min(abs(float(lane_curv)) / 6.0, 1.0)    # 1/6m≈sharpest
        scale = 1.0 - self.steer_pen * ss \
                    - self.cte_pen   * cc \
                    - self.curv_pen  * kk
        scale = float(np.clip(scale, 0.0, 1.0))
        thr = self.v_min + (self.v_max - self.v_min) * scale
        return float(np.clip(thr, self.v_min, self.v_max))
