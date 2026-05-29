"""
Offline optimization pipeline for DNN-based PI gain scheduling.

Workflow:
  1. Load or generate training data
  2. Train 3 DNN performance mapping models
  3. Compute cost function weights from training data
  4. Run grid search over (diameter × speed) grid points
  5. Build 2D gain schedule table
  6. Save models, tables, and visualization plots
"""
import os
import sys
import numpy as np

from config import DATA_DIR, MODEL_DIR, TABLE_DIR, OUTPUT_DIR
from data_generator import load_csv_data, generate_synthetic_data
from dnn_models import train_all_models
from cost_function import compute_ranges, compute_weights
from grid_search import run_full_grid_search, save_gain_table
from utils import (
    plot_training_history, plot_parity, plot_gain_surface, plot_cost_heatmap,
)


def main():
    print("=" * 60)
    print("DNN-based PI Gain Scheduling — Offline Optimization Pipeline")
    print("Application: R2R 6μm thin film tension control")
    print("=" * 60)

    # ================================================================
    # Step 1: Load or Generate Training Data
    # ================================================================
    print("\n[Step 1] Loading training data...")
    data_path = os.path.join(DATA_DIR, "synthetic_training_data.csv")

    if os.path.exists(data_path):
        print(f"  Loading from {data_path}")
        X, y_time, y_over, y_settle = load_csv_data(data_path)
    else:
        print("  No data file found. Generating synthetic FOPDT data...")
        print("  NOTE: Replace with Simulink-generated data for actual use.")
        X, y_time, y_over, y_settle = generate_synthetic_data(
            n_samples=8000, noise=0.03, save=True
        )

    print(f"  Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Features: Kp, Ki, diameter, speed")
    print(f"  τ range: [{y_time.min():.3f}, {y_time.max():.3f}] s")
    print(f"  OS% range: [{y_over.min():.1f}, {y_over.max():.1f}] %")
    print(f"  ts range: [{y_settle.min():.3f}, {y_settle.max():.3f}] s")

    # ================================================================
    # Step 2: Train DNN Models
    # ================================================================
    print("\n[Step 2] Training DNN performance mapping models...")
    models, scalers, histories = train_all_models(
        X, y_time, y_over, y_settle, model_dir=MODEL_DIR
    )

    # Save training history plots
    for name, hist in histories.items():
        plot_training_history(
            hist,
            save_path=os.path.join(OUTPUT_DIR, f"training_history_{name}.png")
        )

    # ================================================================
    # Step 3: Compute Cost Function Weights
    # ================================================================
    print("\n[Step 3] Computing cost function weights...")
    ranges = compute_ranges(y_time, y_over, y_settle)
    weights = compute_weights(ranges)

    print(f"  Metric ranges:")
    print(f"    Time constant: {ranges['time_constant']:.4f} s")
    print(f"    Overshoot:     {ranges['overshoot']:.4f} %")
    print(f"    Settling time: {ranges['settling_time']:.4f} s")
    print(f"  Computed weights (inverse normalization):")
    print(f"    W_time_constant = {weights['time_constant']:.4f}")
    print(f"    W_overshoot      = {weights['overshoot']:.4f}")
    print(f"    W_settling_time  = {weights['settling_time']:.4f}")

    # ================================================================
    # Step 4: Grid Search Optimization
    # ================================================================
    print("\n[Step 4] Running grid search optimization...")
    gain_table = run_full_grid_search(
        models, scalers, weights=weights, ranges=ranges, verbose=True
    )

    # ================================================================
    # Step 5: Save Gain Schedule Table
    # ================================================================
    print("\n[Step 5] Saving gain schedule table...")
    save_gain_table(gain_table, save_dir=TABLE_DIR)

    # ================================================================
    # Step 6: Visualization
    # ================================================================
    print("\n[Step 6] Generating visualization plots...")

    # 3D gain surfaces
    plot_gain_surface(
        gain_table["d_grid"], gain_table["v_grid"],
        gain_table["kp_table"], gain_table["ki_table"],
        save_path=os.path.join(OUTPUT_DIR, "gain_surface.png")
    )

    # Cost heatmap
    plot_cost_heatmap(
        gain_table["d_grid"], gain_table["v_grid"],
        gain_table["score_table"],
        save_path=os.path.join(OUTPUT_DIR, "cost_heatmap.png")
    )

    # ================================================================
    # Step 7: Summary
    # ================================================================
    print("\n" + "=" * 60)
    print("OFFLINE OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"\nOutput files:")
    print(f"  Models:          {MODEL_DIR}/")
    print(f"  Gain tables:     {TABLE_DIR}/")
    print(f"  Plots:           {OUTPUT_DIR}/")
    print(f"\nGain Schedule Table Summary:")
    print(f"  Diameter grid: {gain_table['d_grid']}")
    print(f"  Speed grid:    {gain_table['v_grid']}")
    print(f"\n  Kp range across all grid points: "
          f"[{gain_table['kp_table'].min():.2f}, {gain_table['kp_table'].max():.2f}]")
    print(f"  Ki range across all grid points: "
          f"[{gain_table['ki_table'].min():.1f}, {gain_table['ki_table'].max():.1f}]")
    print(f"\n  Expected physical trend verification:")
    print(f"  Kp at (d_min, v_min) = {gain_table['kp_table'][0, 0]:.2f}  ← empty roll, low speed")
    print(f"  Kp at (d_max, v_max) = {gain_table['kp_table'][-1, -1]:.2f}  ← full roll, high speed")
    if gain_table['kp_table'][-1, -1] > gain_table['kp_table'][0, 0]:
        print(f"  ✓ Kp increases with diameter (as expected — higher inertia needs higher gain)")
    else:
        print(f"  ⚠ Kp trend unexpected — check data quality or model accuracy")

    return 0


if __name__ == "__main__":
    sys.exit(main())
