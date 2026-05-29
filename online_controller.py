"""
Online PI controller with DNN-based gain scheduling and bumpless transfer.

Implements:
  1. Positional PI controller with anti-windup (clamping)
  2. Real-time diameter estimation
  3. Gain lookup with bilinear interpolation
  4. Bumpless transfer when gains change

For 6μm thin film: the PI output should drive a torque-controlled motor
(or speed-controlled with tension feedback).
"""
import numpy as np

from config import (
    CONTROL_PERIOD, TAU_FILTER, TENSION_SETPOINT,
)
from gain_schedule import estimate_diameter, lookup_gains


class GainScheduledPIController:
    """
    PI tension controller with DNN-based gain scheduling.

    Key features:
      - Positional PI algorithm with clamping anti-windup
      - Gains updated from DNN schedule table each control cycle
      - Bumpless transfer via first-order filter on gain changes
      - Diameter estimation from encoder input
    """

    def __init__(self, gain_table, Ts=CONTROL_PERIOD, tau_filter=TAU_FILTER,
                 output_min=-10.0, output_max=10.0):
        """
        Args:
            gain_table: dict with 'd_grid', 'v_grid', 'kp_table', 'ki_table'
            Ts: control period in seconds
            tau_filter: bumpless transfer filter time constant in seconds
            output_min, output_max: PI output saturation limits (e.g., torque N·m)
        """
        self.gain_table = gain_table
        self.Ts = Ts

        # Bumpless transfer filter coefficient
        self.alpha = Ts / (Ts + tau_filter)

        # Output saturation
        self.output_min = output_min
        self.output_max = output_max

        # PI state
        self.integral = 0.0
        self.prev_error = 0.0

        # Current (filtered) gains
        self.Kp_active = 0.0
        self.Ki_active = 0.0

        # Previous target gains for bumpless transfer
        self.Kp_target = 0.0
        self.Ki_target = 0.0

        # Initialized flag
        self._initialized = False

    def reset(self):
        """Reset controller state (for step tests or mode changes)."""
        self.integral = 0.0
        self.prev_error = 0.0

    def update(self, tension_measured, tension_setpoint, diameter, speed):
        """
        Compute PI output for one control cycle.

        Args:
            tension_measured: current tension (N)
            tension_setpoint: target tension (N)
            diameter: current roll diameter (mm)
            speed: current web speed (m/s)

        Returns:
            u: control output (e.g., torque reference)
            info: dict with current gains and internal state
        """
        # 1. Look up optimal gains for current operating point
        Kp_target, Ki_target = lookup_gains(diameter, speed, self.gain_table)

        # 2. Bumpless transfer — smooth gain transition
        if not self._initialized:
            self.Kp_active = Kp_target
            self.Ki_active = Ki_target
            self.Kp_target = Kp_target
            self.Ki_target = Ki_target
            self._initialized = True
        else:
            # First-order filter on target gains
            self.Kp_active = (self.alpha * Kp_target +
                              (1.0 - self.alpha) * self.Kp_active)
            self.Ki_active = (self.alpha * Ki_target +
                              (1.0 - self.alpha) * self.Ki_active)
            self.Kp_target = Kp_target
            self.Ki_target = Ki_target

        # 3. Compute error
        error = tension_setpoint - tension_measured

        # 4. Integral term with anti-windup (clamping)
        self.integral += error * self.Ts

        # 5. PI control law
        u_p = self.Kp_active * error
        u_i = self.Ki_active * self.integral
        u = u_p + u_i

        # 6. Output saturation with anti-windup (conditional integration)
        if u > self.output_max:
            u = self.output_max
            # Back-calculate integral to prevent windup
            self.integral -= error * self.Ts
        elif u < self.output_min:
            u = self.output_min
            self.integral -= error * self.Ts

        self.prev_error = error

        info = {
            "Kp_active": self.Kp_active,
            "Ki_active": self.Ki_active,
            "Kp_target": Kp_target,
            "Ki_target": Ki_target,
            "integral": self.integral,
            "error": error,
            "u_p": u_p,
            "u_i": u_i,
        }
        return u, info


class DiameterEstimator:
    """
    Real-time roll diameter estimator using encoder feedback.

    For unwinding: diameter decreases as film is payed out.
    d(t) = √(d_init² - 4·h·Δθ·d_avg/(2π))
    """

    def __init__(self, d_init, h=FILM_THICKNESS, d_core=DIAMETER_CORE):
        """
        Args:
            d_init: initial diameter in mm
            h: film thickness in mm
            d_core: core diameter in mm
        """
        self.d_init = d_init
        self.d_current = d_init
        self.h = h
        self.d_core = d_core
        self.theta_cumulative = 0.0  # total unwound angle in radians

    def update(self, delta_theta_rad):
        """
        Update diameter estimate given incremental encoder angle.

        Args:
            delta_theta_rad: angle increment this cycle (radians)
                             Positive = unwinding direction

        Returns:
            d: updated diameter estimate in mm
        """
        self.theta_cumulative += delta_theta_rad

        # Arc length unwound this cycle: ΔL = Δθ · d_prev / 2
        delta_L = delta_theta_rad * self.d_current / 2.0  # mm

        # Cross-sectional area reduction
        # ΔA = ΔL · h
        # π/4 · (d_prev² - d_new²) = ΔL · h
        # d_new² = d_prev² - 4·ΔL·h/π
        d_sq = self.d_current**2 - 4.0 * delta_L * self.h / np.pi
        self.d_current = np.sqrt(max(d_sq, self.d_core**2 * 0.15))

        return self.d_current


def run_simulation(controller, diameter_estimator,
                   tension_model_func,
                   duration, speed_profile_func,
                   tension_setpoint=TENSION_SETPOINT):
    """
    Run a closed-loop simulation of the gain-scheduled PI controller.

    Args:
        controller: GainScheduledPIController instance
        diameter_estimator: DiameterEstimator instance
        tension_model_func: function(d, v, u) -> tension — Simulink or simplified model
        duration: simulation duration in seconds
        speed_profile_func: function(t) -> speed in m/s
        tension_setpoint: target tension in N

    Returns:
        dict with time series: t, tension, u, kp, ki, diameter, speed
    """
    n_steps = int(duration / controller.Ts)
    t = np.linspace(0, duration, n_steps)

    tension_hist = np.zeros(n_steps)
    u_hist = np.zeros(n_steps)
    kp_hist = np.zeros(n_steps)
    ki_hist = np.zeros(n_steps)
    d_hist = np.zeros(n_steps)
    v_hist = np.zeros(n_steps)

    # Simulate a step change in tension setpoint for response analysis
    # First 20% of duration: low setpoint, then step to high
    sp_low = 3.0
    sp_high = tension_setpoint
    step_time = duration * 0.2

    controller.reset()

    for k in range(n_steps):
        tk = t[k]
        v = speed_profile_func(tk)
        d = diameter_estimator.d_current

        # Tension setpoint with step
        sp = sp_high if tk >= step_time else sp_low

        # Controller update
        u, info = controller.update(
            tension_hist[max(k-1, 0)], sp, d, v
        )
        if k == 0:
            # Initialize with a reasonable tension value
            tension = sp_low

        # Plant model (tension dynamics)
        tension = tension_model_func(d, v, u, tension_hist[max(k-1, 0)])

        # Simulate encoder (speed → angular velocity → angle increment)
        omega = v / (d / 2000.0)  # rad/s (d/2000 = radius in m)
        delta_theta = omega * controller.Ts
        diameter_estimator.update(delta_theta)

        tension_hist[k] = tension
        u_hist[k] = u
        kp_hist[k] = info["Kp_active"]
        ki_hist[k] = info["Ki_active"]
        d_hist[k] = d
        v_hist[k] = v

    return {
        "t": t,
        "tension": tension_hist,
        "u": u_hist,
        "kp": kp_hist,
        "ki": ki_hist,
        "diameter": d_hist,
        "speed": v_hist,
        "setpoint_low": sp_low,
        "setpoint_high": sp_high,
        "step_time": step_time,
    }
