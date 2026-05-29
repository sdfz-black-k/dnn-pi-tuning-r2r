"""
Data interface for R2R tension control training data.

Supports:
  1. Loading from CSV (output from Simulink or real experiments)
  2. Generating synthetic FOPDT data for algorithm validation

Expected CSV columns:
  Kp, Ki, diameter_mm, speed_ms, time_constant_s, overshoot_pct, settling_time_s

When Simulink data is not yet available, use generate_synthetic_data()
to create realistic FOPDT-based test data for pipeline validation.

The synthetic model accounts for the key physical effect:
  - Larger diameter → higher rotational inertia J ∝ d⁴
  - Higher inertia → larger time constant → need higher Kp, Ki
"""
import numpy as np
import pandas as pd
import os

from config import (
    KP_MIN, KP_MAX, KP_STEP_SEARCH,
    KI_MIN, KI_MAX, KI_STEP_SEARCH,
    DIAMETER_CORE, DIAMETER_FULL,
    SPEED_MIN, SPEED_MAX,
    N_DIAMETER_GRID, N_SPEED_GRID,
    DATA_DIR,
)


def load_csv_data(filepath):
    """Load training data from CSV file.

    Expected columns: Kp, Ki, diameter_mm, speed_ms,
                      time_constant_s, overshoot_pct, settling_time_s
    """
    df = pd.read_csv(filepath)
    required = ["Kp", "Ki", "diameter_mm", "speed_ms",
                "time_constant_s", "overshoot_pct", "settling_time_s"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    X = df[["Kp", "Ki", "diameter_mm", "speed_ms"]].values.astype(np.float32)
    y_time = df["time_constant_s"].values.astype(np.float32)
    y_over = df["overshoot_pct"].values.astype(np.float32)
    y_settle = df["settling_time_s"].values.astype(np.float32)

    return X, y_time, y_over, y_settle


def save_csv_data(X, y_time, y_over, y_settle, filepath):
    """Save generated data to CSV."""
    df = pd.DataFrame({
        "Kp": X[:, 0],
        "Ki": X[:, 1],
        "diameter_mm": X[:, 2],
        "speed_ms": X[:, 3],
        "time_constant_s": y_time,
        "overshoot_pct": y_over,
        "settling_time_s": y_settle,
    })
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath} ({len(df)} samples)")


def generate_synthetic_data(n_samples=5000, noise=0.03, seed=42,
                            save=True):
    """
    Generate synthetic R2R tension control data based on FOPDT model
    with diameter-dependent dynamics.

    Physics rationale:
      - Rotational inertia J ∝ d⁴ (d = roll diameter)
      - Time constant τ ∝ J / (Kp_equivalent)
      - Effective gain changes with diameter due to moment arm change

    This is a simplified model for algorithm validation. Real data from
    the Simulink model (Chapter 3) should replace this for actual use.

    Args:
        n_samples: number of random (d,v,Kp,Ki) combinations
        noise: relative noise level
        seed: random seed
        save: whether to save CSV to DATA_DIR

    Returns:
        X, y_time, y_over, y_settle
    """
    rng = np.random.default_rng(seed)

    # Sample parameter space
    Kp_vals = rng.uniform(KP_MIN, KP_MAX, n_samples)
    Ki_vals = rng.uniform(KI_MIN, KI_MAX, n_samples)
    d_vals = rng.uniform(DIAMETER_CORE, DIAMETER_FULL, n_samples)
    v_vals = rng.uniform(SPEED_MIN, SPEED_MAX, n_samples)

    X = np.column_stack([Kp_vals, Ki_vals, d_vals, v_vals])

    # ---- FOPDT model with diameter-dependent parameters ----
    # Normalized diameter: 0 = empty core, 1 = full roll
    d_norm = (d_vals - DIAMETER_CORE) / (DIAMETER_FULL - DIAMETER_CORE)

    # Inertia ratio: full/empty ≈ (182/76)⁴ ≈ 32.8×
    # Effective system gain increases with diameter (larger moment arm)
    # Effective time constant increases with diameter (higher inertia)
    J_ratio = 1.0 + 31.8 * d_norm  # inertia scaling factor: 1 → 32.8
    gain_factor = 1.0 + 0.5 * d_norm  # modest gain increase with diameter

    # Speed effect: higher speed → faster dynamics (shorter residence time)
    speed_factor = 1.0 / np.sqrt(v_vals / SPEED_MIN)

    # Base system time constant (scaled by inertia and speed)
    base_tau = 0.3 * J_ratio * speed_factor  # seconds

    # Effective delay (transport lag)
    delay = 0.02 * speed_factor  # seconds, very small for thin film

    # Closed-loop time constant approximation
    # τ_cl ≈ base_tau / (1 + Kp * gain_factor)
    loop_gain = Kp_vals * gain_factor
    time_constant = base_tau / (1.0 + loop_gain)
    # Add delay contribution
    time_constant = time_constant + delay

    # Overshoot: function of damping ratio ζ
    # ζ ≈ (1 + Ki_vals * base_tau) / (2 * sqrt(Kp_vals * Ki_vals * base_tau))
    # Simplified: overshoot increases with Kp, decreases with Ki
    # Also modulated by inertia — larger inertia has more overshoot potential
    zeta_denom = 2.0 * np.sqrt(np.maximum(Kp_vals * Ki_vals * base_tau, 1e-6))
    zeta = (1.0 + Ki_vals * base_tau) / zeta_denom
    zeta = np.clip(zeta, 0.1, 5.0)

    # Overshoot % from damping ratio: OS% = 100 * exp(-π·ζ/√(1-ζ²))
    zeta_clipped = np.clip(zeta, 0.0, 0.99)
    os_raw = 100.0 * np.exp(-np.pi * zeta_clipped / np.sqrt(1.0 - zeta_clipped**2 + 1e-10))
    # Scale by inertia: larger rolls tend to overshoot more
    overshoot = os_raw * (1.0 + 0.3 * d_norm)

    # Settling time: ts ≈ 4 / (ζ·ωn) for 2% criterion
    # ωn ≈ sqrt(Kp * gain_factor / base_tau)
    omega_n = np.sqrt(np.maximum(Kp_vals * gain_factor / base_tau, 1e-6))
    settling_time = 4.0 / np.maximum(zeta * omega_n, 1e-6) + delay

    # ---- Add noise ----
    time_constant *= (1.0 + noise * rng.standard_normal(n_samples))
    overshoot *= (1.0 + noise * rng.standard_normal(n_samples))
    settling_time *= (1.0 + noise * rng.standard_normal(n_samples))

    # ---- Filter unstable regions ----
    valid = (
        (time_constant > 0.01) & (time_constant < 10.0) &
        (overshoot > 0) & (overshoot < 100) &
        (settling_time > 0.01) & (settling_time < 20.0)
    )
    X = X[valid]
    time_constant = time_constant[valid]
    overshoot = overshoot[valid]
    settling_time = settling_time[valid]

    print(f"Synthetic data: {len(X)} valid samples (from {n_samples} generated)")

    if save:
        path = os.path.join(DATA_DIR, "synthetic_training_data.csv")
        save_csv_data(X, time_constant, overshoot, settling_time, path)

    return X, time_constant, overshoot, settling_time


def generate_grid_search_space():
    """
    Generate the (Kp, Ki) search space for grid search optimization.

    Returns:
        kp_grid, ki_grid: 1D arrays of search values
    """
    kp_vals = np.arange(KP_MIN, KP_MAX + KP_STEP_SEARCH / 2, KP_STEP_SEARCH)
    ki_vals = np.arange(KI_MIN, KI_MAX + KI_STEP_SEARCH / 2, KI_STEP_SEARCH)
    return kp_vals, ki_vals
