"""
Grid search optimization engine.

For each grid point (diameter_i, speed_j):
  1. Generate (Kp, Ki) candidates in search space
  2. Use DNN models to predict performance metrics
  3. Compute weighted cost score
  4. Select (Kp*, Ki*) = argmin Score

Reference: Ali et al. (2025) — grid search over DNN-predicted metrics.
"""
import numpy as np
import os

from config import (
    DIAMETER_CORE, DIAMETER_FULL, N_DIAMETER_GRID,
    SPEED_MIN, SPEED_MAX, N_SPEED_GRID,
    TABLE_DIR,
)
from dnn_models import predict_metrics
from cost_function import compute_score, compute_ranges, compute_weights
from data_generator import generate_grid_search_space


def build_grid_points():
    """Build (diameter, speed) grid points for gain scheduling."""
    d_vals = np.linspace(DIAMETER_CORE, DIAMETER_FULL, N_DIAMETER_GRID)
    v_vals = np.linspace(SPEED_MIN, SPEED_MAX, N_SPEED_GRID)
    return d_vals, v_vals


def build_search_candidates(kp_vals, ki_vals, d, v):
    """
    Create candidate input array for all (Kp, Ki) combos at a single (d, v).

    Args:
        kp_vals, ki_vals: 1D search arrays
        d, v: scalar values for this grid point

    Returns:
        X_candidates: [N_candidates, 4] array
    """
    n_kp, n_ki = len(kp_vals), len(ki_vals)
    n_total = n_kp * n_ki

    Kp_grid, Ki_grid = np.meshgrid(kp_vals, ki_vals)
    X = np.column_stack([
        Kp_grid.ravel(),
        Ki_grid.ravel(),
        np.full(n_total, d),
        np.full(n_total, v),
    ])
    return X


def grid_search_at_point(models, scalers, d, v, kp_vals, ki_vals,
                         weights, ranges):
    """
    Run grid search at a single (d, v) grid point.

    Args:
        models, scalers: trained DNN models and scalers
        d, v: scalar grid point
        kp_vals, ki_vals: search arrays
        weights, ranges: cost function parameters

    Returns:
        dict with keys: Kp_opt, Ki_opt, score_opt, scores, kp_grid, ki_grid
    """
    n_kp, n_ki = len(kp_vals), len(ki_vals)

    X = build_search_candidates(kp_vals, ki_vals, d, v)
    tc, os_pct, st = predict_metrics(models, scalers, X)

    scores = compute_score(tc, os_pct, st, weights, ranges)
    scores_2d = scores.reshape(n_ki, n_kp)

    best_idx = np.argmin(scores)
    best_i = best_idx // n_kp
    best_j = best_idx % n_kp

    return {
        "Kp_opt": float(kp_vals[best_j]),
        "Ki_opt": float(ki_vals[best_i]),
        "score_opt": float(scores[best_idx]),
        "scores": scores_2d,
        "kp_grid": kp_vals.copy(),
        "ki_grid": ki_vals.copy(),
        "tc_opt": float(tc[best_idx]),
        "os_opt": float(os_pct[best_idx]),
        "ts_opt": float(st[best_idx]),
    }


def run_full_grid_search(models, scalers, weights=None, ranges=None,
                         verbose=True):
    """
    Run grid search over all (d, v) grid points.

    Option A: weights/ranges pre-computed from training data.
    Option B: if not provided, uses default weighting (all equal).

    Returns:
        gain_table: dict with 'd_grid', 'v_grid', 'kp_table', 'ki_table',
                    'score_table', 'all_results'
    """
    d_vals, v_vals = build_grid_points()
    kp_vals, ki_vals = generate_grid_search_space()

    n_d, n_v = len(d_vals), len(v_vals)
    kp_table = np.zeros((n_d, n_v))
    ki_table = np.zeros((n_d, n_v))
    score_table = np.zeros((n_d, n_v))
    all_results = []

    # Default weights if not provided
    if weights is None:
        weights = {"time_constant": 0.5, "overshoot": 0.28, "settling_time": 0.22}
    if ranges is None:
        ranges = {"time_constant": 1.0, "overshoot": 1.0, "settling_time": 1.0}

    print(f"\n========== Grid Search: {n_d}×{n_v} = {n_d*n_v} points ==========")
    print(f"Diameter: {DIAMETER_CORE}–{DIAMETER_FULL} mm, "
          f"Speed: {SPEED_MIN}–{SPEED_MAX} m/s")
    print(f"Search space: Kp ∈ [{kp_vals[0]}, {kp_vals[-1]}] "
          f"({len(kp_vals)} pts), Ki ∈ [{ki_vals[0]}, {ki_vals[-1]}] "
          f"({len(ki_vals)} pts)")
    print(f"Total evaluations: {n_d*n_v*len(kp_vals)*len(ki_vals)}")

    for i, d in enumerate(d_vals):
        for j, v in enumerate(v_vals):
            result = grid_search_at_point(
                models, scalers, d, v, kp_vals, ki_vals, weights, ranges
            )
            kp_table[i, j] = result["Kp_opt"]
            ki_table[i, j] = result["Ki_opt"]
            score_table[i, j] = result["score_opt"]
            all_results.append(result)

            if verbose:
                print(f"  d={d:.1f}mm, v={v:.1f}m/s → "
                      f"Kp={result['Kp_opt']:.2f}, Ki={result['Ki_opt']:.1f}, "
                      f"Score={result['score_opt']:.4f}")

    gain_table = {
        "d_grid": d_vals,
        "v_grid": v_vals,
        "kp_table": kp_table,
        "ki_table": ki_table,
        "score_table": score_table,
        "all_results": all_results,
    }

    return gain_table


def save_gain_table(gain_table, save_dir=TABLE_DIR):
    """Save gain schedule tables as .npy files and CSV."""
    os.makedirs(save_dir, exist_ok=True)

    np.save(os.path.join(save_dir, "d_grid.npy"), gain_table["d_grid"])
    np.save(os.path.join(save_dir, "v_grid.npy"), gain_table["v_grid"])
    np.save(os.path.join(save_dir, "kp_table.npy"), gain_table["kp_table"])
    np.save(os.path.join(save_dir, "ki_table.npy"), gain_table["ki_table"])
    np.save(os.path.join(save_dir, "score_table.npy"), gain_table["score_table"])

    # Also save human-readable CSV
    import pandas as pd
    n_d, n_v = gain_table["kp_table"].shape
    rows = []
    for i in range(n_d):
        for j in range(n_v):
            rows.append({
                "diameter_mm": gain_table["d_grid"][i],
                "speed_ms": gain_table["v_grid"][j],
                "Kp_opt": gain_table["kp_table"][i, j],
                "Ki_opt": gain_table["ki_table"][i, j],
                "score": gain_table["score_table"][i, j],
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(save_dir, "gain_schedule_table.csv"), index=False)
    print(f"Gain schedule table saved to {save_dir}")


def load_gain_table(load_dir=TABLE_DIR):
    """Load gain schedule tables from disk."""
    gain_table = {
        "d_grid": np.load(os.path.join(load_dir, "d_grid.npy")),
        "v_grid": np.load(os.path.join(load_dir, "v_grid.npy")),
        "kp_table": np.load(os.path.join(load_dir, "kp_table.npy")),
        "ki_table": np.load(os.path.join(load_dir, "ki_table.npy")),
        "score_table": np.load(os.path.join(load_dir, "score_table.npy")),
    }
    return gain_table
