"""
Utility functions: normalization, metrics, visualization.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import joblib
import os


def normalize_data(train_data, val_data=None, scaler_path=None):
    """Fit StandardScaler on training data, transform train/val."""
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_data)
    if scaler_path:
        joblib.dump(scaler, scaler_path)

    if val_data is not None:
        val_scaled = scaler.transform(val_data)
        return train_scaled, val_scaled, scaler
    return train_scaled, scaler


def inverse_normalize(data, scaler):
    """Reverse StandardScaler transform."""
    return scaler.inverse_transform(data)


def compute_r2(y_true, y_pred):
    """Compute R² score."""
    return r2_score(y_true, y_pred)


def compute_rmse(y_true, y_pred):
    """Compute Root Mean Square Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def plot_training_history(history, save_path):
    """Plot and save training/validation loss curves."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["train_loss"], label="Train Loss", linewidth=1.2)
    ax.plot(history["val_loss"], label="Val Loss", linewidth=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE Loss")
    ax.set_title("DNN Training History")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_parity(y_true, y_pred, metric_name, save_path):
    """Plot predicted vs actual parity plot."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.5, s=10)
    min_v = min(y_true.min(), y_pred.min())
    max_v = max(y_true.max(), y_pred.max())
    ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"{metric_name} — Parity Plot (R²={compute_r2(y_true, y_pred):.4f})")
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gain_surface(d_grid, v_grid, kp_table, ki_table, save_path):
    """Plot 3D surfaces of Kp and Ki over diameter-speed grid."""
    D, V = np.meshgrid(d_grid, v_grid)

    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(121, projection="3d")
    surf1 = ax1.plot_surface(D, V, kp_table.T, cmap="viridis", edgecolor="none", alpha=0.9)
    ax1.set_xlabel("Diameter (mm)")
    ax1.set_ylabel("Speed (m/s)")
    ax1.set_zlabel("Optimal Kp")
    ax1.set_title("Optimal Kp over Operating Conditions")
    fig.colorbar(surf1, ax=ax1, shrink=0.5)

    ax2 = fig.add_subplot(122, projection="3d")
    surf2 = ax2.plot_surface(D, V, ki_table.T, cmap="plasma", edgecolor="none", alpha=0.9)
    ax2.set_xlabel("Diameter (mm)")
    ax2.set_ylabel("Speed (m/s)")
    ax2.set_zlabel("Optimal Ki")
    ax2.set_title("Optimal Ki over Operating Conditions")
    fig.colorbar(surf2, ax=ax2, shrink=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cost_heatmap(d_grid, v_grid, score_table, save_path):
    """Plot cost function score as heatmap."""
    D, V = np.meshgrid(d_grid, v_grid)

    fig, ax = plt.subplots(figsize=(10, 7))
    c = ax.pcolormesh(D, V, score_table.T, cmap="RdYlBu_r", shading="auto")
    ax.set_xlabel("Diameter (mm)")
    ax.set_ylabel("Speed (m/s)")
    ax.set_title("Optimal Cost Score over Operating Conditions")
    fig.colorbar(c, ax=ax, label="Score")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
