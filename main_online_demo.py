"""
Online gain-scheduled PI controller demonstration.

Simulates closed-loop tension control during an unwinding cycle:
  - Diameter decreases from 182mm (full) to 76mm (core)
  - Speed profile with step changes
  - Gain-scheduled PI vs fixed PI comparison

For 6μm thin film — verifies that gain scheduling:
  1. Reduces overshoot at small diameters (prevents tearing)
  2. Maintains fast response at large diameters
  3. Provides bumpless gain transitions
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import sys

from config import (
    CONTROL_PERIOD, TAU_FILTER, TENSION_SETPOINT,
    DIAMETER_CORE, DIAMETER_FULL, SPEED_MIN, SPEED_MAX,
    FILM_THICKNESS, OUTPUT_DIR, TABLE_DIR,
)
from grid_search import load_gain_table
from online_controller import (
    GainScheduledPIController, DiameterEstimator, run_simulation,
)


def simple_tension_model(d, v, u, prev_tension):
    """
    Simplified R2R tension plant model for demonstration.

    Models the tension dynamics as a first-order system with:
      - Gain that depends on diameter (larger d → larger moment arm → higher gain)
      - Time constant that increases with diameter (larger d → higher inertia)
      - Transport delay negligible for thin film

    Replace with actual Simulink model output or experimental data for real use.

    Args:
        d: diameter (mm)
        v: speed (m/s)
        u: controller output (torque reference)
        prev_tension: previous tension value (N)

    Returns:
        tension: current tension (N)
    """
    Ts = CONTROL_PERIOD

    # Diameter-dependent plant parameters
    d_norm = (d - DIAMETER_CORE) / (DIAMETER_FULL - DIAMETER_CORE)

    # System gain: larger diameter → larger moment arm → higher gain
    K_plant = 0.5 + 1.0 * d_norm

    # System time constant: larger diameter → higher inertia → slower
    tau_plant = 0.05 + 0.3 * d_norm

    # Speed effect: higher speed → slight reduction in effective time constant
    tau_plant *= np.sqrt(1.0 / max(v / SPEED_MIN, 0.5))

    # First-order discretized dynamics
    alpha_plant = Ts / (Ts + tau_plant)
    tension = (1.0 - alpha_plant) * prev_tension + alpha_plant * (K_plant * u)

    return tension


def run_comparison(gain_table):
    """
    Run gain-scheduled PI vs fixed-PI comparison.

    Simulates an unwinding cycle from full to empty roll.
    """
    duration = 60.0  # simulate 60 seconds of unwinding
    n_steps = int(duration / CONTROL_PERIOD)
    t = np.linspace(0, duration, n_steps)

    # Speed profile: ramp up, hold, ramp down
    def speed_profile(tk):
        if tk < 5:
            return 3.0  # startup
        elif tk < 25:
            return 3.0 + (tk - 5) * 7.0 / 20.0  # ramp to 10 m/s
        elif tk < 45:
            return 10.0  # steady high speed
        else:
            return 10.0 - (tk - 45) * 7.0 / 10.0  # ramp down

    # ---- Gain-Scheduled Controller ----
    gs_controller = GainScheduledPIController(gain_table, Ts=CONTROL_PERIOD)
    gs_controller.reset()

    # ---- Fixed-PI Controller (for comparison) ----
    # Use the gain table's middle point as fixed gains
    mid_i = len(gain_table["d_grid"]) // 2
    mid_j = len(gain_table["v_grid"]) // 2
    fixed_kp = float(gain_table["kp_table"][mid_i, mid_j])
    fixed_ki = float(gain_table["ki_table"][mid_i, mid_j])

    fixed_controller = GainScheduledPIController(gain_table, Ts=CONTROL_PERIOD)
    fixed_controller.reset()
    # Override to use fixed gains
    fixed_controller.Kp_active = fixed_kp
    fixed_controller.Ki_active = fixed_ki
    fixed_controller.Kp_target = fixed_kp
    fixed_controller.Ki_target = fixed_ki
    fixed_controller._initialized = True

    # Diameter estimators
    d_init = DIAMETER_FULL  # start from full roll
    d_est_gs = DiameterEstimator(d_init=d_init)
    d_est_fixed = DiameterEstimator(d_init=d_init)

    # Storage
    tension_gs = np.zeros(n_steps)
    tension_fixed = np.zeros(n_steps)
    u_gs = np.zeros(n_steps)
    u_fixed = np.zeros(n_steps)
    kp_gs = np.zeros(n_steps)
    ki_gs = np.zeros(n_steps)
    d_hist = np.zeros(n_steps)
    v_hist = np.zeros(n_steps)

    # Step test parameters
    sp_low = 3.0
    sp_high = TENSION_SETPOINT
    step_time = 3.0

    for k in range(n_steps):
        tk = t[k]
        v = speed_profile(tk)

        # Tension setpoint with step
        sp = sp_high if tk >= step_time else sp_low

        # Get previous tensions
        prev_gs = tension_gs[k - 1] if k > 0 else sp_low
        prev_fixed = tension_fixed[k - 1] if k > 0 else sp_low

        # Gain-scheduled controller
        d_gs = d_est_gs.d_current
        u_g, info_gs = gs_controller.update(prev_gs, sp, d_gs, v)
        tension_gs[k] = simple_tension_model(d_gs, v, u_g, prev_gs)

        # Fixed-PI controller
        d_fixed = d_est_fixed.d_current
        u_f, info_fixed = fixed_controller.update(prev_fixed, sp, d_fixed, v)
        tension_fixed[k] = simple_tension_model(d_fixed, v, u_f, prev_fixed)

        # Update diameter (unwinding)
        omega_gs = v / (d_gs / 2000.0)  # rad/s
        delta_theta_gs = omega_gs * CONTROL_PERIOD
        d_est_gs.update(delta_theta_gs)

        omega_fixed = v / (d_fixed / 2000.0)
        delta_theta_fixed = omega_fixed * CONTROL_PERIOD
        d_est_fixed.update(delta_theta_fixed)

        # Store
        kp_gs[k] = info_gs["Kp_active"]
        ki_gs[k] = info_gs["Ki_active"]
        u_gs[k] = u_g
        u_fixed[k] = u_f
        d_hist[k] = d_gs
        v_hist[k] = v

    return {
        "t": t,
        "tension_gs": tension_gs,
        "tension_fixed": tension_fixed,
        "u_gs": u_gs,
        "u_fixed": u_fixed,
        "kp_gs": kp_gs,
        "ki_gs": ki_gs,
        "diameter": d_hist,
        "speed": v_hist,
        "fixed_kp": fixed_kp,
        "fixed_ki": fixed_ki,
        "setpoint_low": sp_low,
        "setpoint_high": sp_high,
        "step_time": step_time,
    }


def plot_comparison(results, save_dir=OUTPUT_DIR):
    """Plot gain-scheduled vs fixed-PI comparison."""
    t = results["t"]

    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)

    # --- Tension response ---
    ax = axes[0]
    ax.plot(t, results["tension_gs"], linewidth=1.2, label="Gain-Scheduled PI", color="C0")
    ax.plot(t, results["tension_fixed"], linewidth=1.2, label=f"Fixed PI (Kp={results['fixed_kp']:.1f}, Ki={results['fixed_ki']:.0f})", color="C1", alpha=0.7)
    ax.axhline(results["setpoint_low"], color="gray", linestyle="--", alpha=0.4)
    ax.axhline(results["setpoint_high"], color="gray", linestyle="--", alpha=0.4)
    ax.axvline(results["step_time"], color="red", linestyle=":", alpha=0.4, label="Step")
    ax.set_ylabel("Tension (N)")
    ax.set_title("Tension Response: Gain-Scheduled vs Fixed PI")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Control output ---
    ax = axes[1]
    ax.plot(t, results["u_gs"], linewidth=1, label="Gain-Scheduled", color="C0")
    ax.plot(t, results["u_fixed"], linewidth=1, label="Fixed PI", color="C1", alpha=0.7)
    ax.set_ylabel("Control Output")
    ax.set_title("Controller Output")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Scheduled gains ---
    ax = axes[2]
    ax.plot(t, results["kp_gs"], linewidth=1, label="Kp (gain-scheduled)", color="C0")
    ax.axhline(results["fixed_kp"], color="C1", linestyle="--", alpha=0.5, label=f"Kp (fixed) = {results['fixed_kp']:.1f}")
    ax_twin = ax.twinx()
    ax_twin.plot(t, results["ki_gs"], linewidth=1, label="Ki (gain-scheduled)", color="C2")
    ax_twin.axhline(results["fixed_ki"], color="C3", linestyle="--", alpha=0.5, label=f"Ki (fixed) = {results['fixed_ki']:.0f}")
    ax.set_ylabel("Kp")
    ax_twin.set_ylabel("Ki")
    ax.set_title("PI Gains Evolution (Gain-Scheduled)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7)
    ax.grid(True, alpha=0.3)

    # --- Diameter and Speed ---
    ax = axes[3]
    ax.plot(t, results["diameter"], linewidth=1.5, label="Diameter (mm)", color="purple")
    ax_twin = ax.twinx()
    ax_twin.plot(t, results["speed"], linewidth=1, label="Speed (m/s)", color="brown", alpha=0.6)
    ax.set_ylabel("Diameter (mm)")
    ax_twin.set_ylabel("Speed (m/s)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Operating Conditions")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "comparison_gs_vs_fixed.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_metrics(t, tension, setpoint, step_time, settle_band=0.02):
    """Extract step response metrics."""
    idx_step = np.searchsorted(t, step_time)
    post_step = tension[idx_step:]
    sp = setpoint

    # Overshoot
    max_val = np.max(post_step)
    overshoot_pct = max(0, (max_val - sp) / abs(sp - tension[idx_step - 1]) * 100) if idx_step > 0 else 0

    # Settling time (2% band)
    band = settle_band * abs(sp)
    settled_idx = None
    for i in range(len(post_step)):
        if abs(post_step[i] - sp) > band:
            settled_idx = i
    settling_time = t[idx_step + settled_idx] - step_time if settled_idx is not None else t[-1] - step_time

    return {
        "overshoot_pct": overshoot_pct,
        "settling_time": settling_time,
        "final_value": np.mean(post_step[-100:]),
        "steady_state_error": abs(np.mean(post_step[-100:]) - sp),
    }


def main():
    print("=" * 60)
    print("Online Gain-Scheduled PI Controller — Demonstration")
    print("Application: R2R 6μm thin film tension control")
    print("=" * 60)

    # Load gain schedule table
    print("\n[1] Loading gain schedule table...")
    try:
        gain_table = load_gain_table(TABLE_DIR)
        print(f"  Loaded from {TABLE_DIR}")
    except FileNotFoundError:
        print("  ERROR: Gain table not found. Run main_offline.py first.")
        return 1

    print(f"  Grid: {len(gain_table['d_grid'])} diameter × {len(gain_table['v_grid'])} speed = "
          f"{gain_table['kp_table'].size} points")

    # Run comparison simulation
    print("\n[2] Running closed-loop simulation...")
    results = run_comparison(gain_table)

    # Compute metrics
    print("\n[3] Computing performance metrics...")
    gs_metrics = compute_metrics(
        results["t"], results["tension_gs"],
        results["setpoint_high"], results["step_time"]
    )
    fixed_metrics = compute_metrics(
        results["t"], results["tension_fixed"],
        results["setpoint_high"], results["step_time"]
    )

    print(f"\n  {'Metric':<25} {'Gain-Scheduled':<18} {'Fixed PI':<18}")
    print(f"  {'-'*60}")
    print(f"  {'Overshoot %':<25} {gs_metrics['overshoot_pct']:<18.2f} {fixed_metrics['overshoot_pct']:<18.2f}")
    print(f"  {'Settling time (s)':<25} {gs_metrics['settling_time']:<18.3f} {fixed_metrics['settling_time']:<18.3f}")
    print(f"  {'Steady-state error':<25} {gs_metrics['steady_state_error']:<18.4f} {fixed_metrics['steady_state_error']:<18.4f}")

    # Plot comparison
    print("\n[4] Generating comparison plots...")
    plot_comparison(results, save_dir=OUTPUT_DIR)
    print(f"  Saved to {OUTPUT_DIR}/comparison_gs_vs_fixed.png")

    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
