"""
DNN performance mapping models for R2R tension control.

Architecture: 3 independent models predicting time constant, overshoot%, settling time
from inputs (Kp, Ki, diameter, speed). Separate models prevent objective conflict.

Reference: Ali et al. (2025) IJAMT 141:2709–2724.
"""
import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import train_test_split
import joblib
import os

from config import (
    ARCH_TIME_CONSTANT, ARCH_OVERSHOOT, ARCH_SETTLING_TIME,
    DNN_EPOCHS, DNN_BATCH_SIZE, DNN_LR_INITIAL, DNN_LR_DECAY_RATE,
    DNN_DROPOUT, DNN_VAL_SPLIT, DNN_R2_TARGET, MODEL_DIR,
)
from utils import normalize_data, inverse_normalize, compute_r2, compute_rmse


def build_mlp(architecture, dropout=DNN_DROPOUT):
    """Build an MLP from architecture list [in_dim, ...hidden..., out_dim]."""
    layers = []
    for i in range(len(architecture) - 1):
        in_f = architecture[i]
        out_f = architecture[i + 1]
        layers.append(nn.Linear(in_f, out_f))
        if i < len(architecture) - 2:  # not output layer
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def train_single_model(model, X_train, y_train, X_val, y_val,
                       epochs=DNN_EPOCHS, batch_size=DNN_BATCH_SIZE,
                       lr_init=DNN_LR_INITIAL, decay_rate=DNN_LR_DECAY_RATE,
                       target_r2=DNN_R2_TARGET, model_name="model"):
    """Train one DNN model with exponential LR decay. Returns model + history."""
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr_init)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        # Learning rate decay
        lr = lr_init * (decay_rate ** (epoch // 100))
        for g in optimizer.param_groups:
            g["lr"] = lr

        # Shuffle and batch training
        model.train()
        perm = torch.randperm(len(X_train_t))
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, len(X_train_t), batch_size):
            idx = perm[i:i + batch_size]
            Xb, yb = X_train_t[idx], y_train_t[idx]
            pred = model(Xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_losses.append(np.sqrt(epoch_loss / n_batches))

        # Validation loss
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = torch.sqrt(criterion(val_pred, y_val_t)).item()
            val_losses.append(val_loss)

        # Early check — report progress
        if (epoch + 1) % 200 == 0:
            with torch.no_grad():
                train_r2 = compute_r2(y_train, model(X_train_t).numpy().ravel())
                val_r2 = compute_r2(y_val, val_pred.numpy().ravel())
            print(f"  [{model_name}] Epoch {epoch+1}/{epochs} | "
                  f"Train R²={train_r2:.4f} | Val R²={val_r2:.4f} | LR={lr:.6f}")

    model.eval()
    return model, {"train_loss": train_losses, "val_loss": val_losses}


def train_all_models(X, y_time, y_over, y_settle, model_dir=MODEL_DIR):
    """
    Train the 3 DNN models.

    Args:
        X: input features [N, 4] = [Kp, Ki, diameter, speed]
        y_time, y_over, y_settle: target arrays [N]
        model_dir: directory to save models and scalers

    Returns:
        models: dict with keys 'time_constant', 'overshoot', 'settling_time'
        scalers: dict with 'X', 'y_time', 'y_over', 'y_settle'
    """
    # Split data
    X_train, X_val, yt_train, yt_val, yo_train, yo_val, ys_train, ys_val = train_test_split(
        X, y_time, y_over, y_settle, test_size=DNN_VAL_SPLIT, random_state=42
    )

    # Normalize
    X_train_s, X_val_s, scaler_X = normalize_data(
        X_train, X_val, scaler_path=os.path.join(model_dir, "scaler_X.pkl")
    )

    yt_train_s, yt_val_s, scaler_yt = normalize_data(
        yt_train.reshape(-1, 1), yt_val.reshape(-1, 1),
        scaler_path=os.path.join(model_dir, "scaler_yt.pkl")
    )
    yo_train_s, yo_val_s, scaler_yo = normalize_data(
        yo_train.reshape(-1, 1), yo_val.reshape(-1, 1),
        scaler_path=os.path.join(model_dir, "scaler_yo.pkl")
    )
    ys_train_s, ys_val_s, scaler_ys = normalize_data(
        ys_train.reshape(-1, 1), ys_val.reshape(-1, 1),
        scaler_path=os.path.join(model_dir, "scaler_ys.pkl")
    )

    task_configs = [
        ("time_constant", ARCH_TIME_CONSTANT, X_train_s, yt_train_s, X_val_s, yt_val_s),
        ("overshoot", ARCH_OVERSHOOT, X_train_s, yo_train_s, X_val_s, yo_val_s),
        ("settling_time", ARCH_SETTLING_TIME, X_train_s, ys_train_s, X_val_s, ys_val_s),
    ]

    models = {}
    histories = {}

    print("\n========== Training DNN Models ==========")
    for name, arch, Xtr, ytr, Xv, yv in task_configs:
        print(f"\n--- Training {name} model (arch={arch}) ---")
        model = build_mlp(arch)
        model, hist = train_single_model(model, Xtr, ytr, Xv, yv, model_name=name)
        models[name] = model
        histories[name] = hist

        # Save
        torch.save(model.state_dict(), os.path.join(model_dir, f"dnn_{name}.pt"))

    scalers = {
        "X": scaler_X, "y_time": scaler_yt,
        "y_over": scaler_yo, "y_settle": scaler_ys,
    }

    # Print final R² scores
    print("\n========== Final Model Performance ==========")
    for name, model in models.items():
        scaler_y = scalers[f"y_{ {'time_constant':'time','overshoot':'over','settling_time':'settle'}[name] }"]
        with torch.no_grad():
            if name == "time_constant":
                y_true = yt_val
                y_pred = inverse_normalize(
                    model(torch.tensor(X_val_s, dtype=torch.float32)).numpy(), scaler_yt
                ).ravel()
            elif name == "overshoot":
                y_true = yo_val
                y_pred = inverse_normalize(
                    model(torch.tensor(X_val_s, dtype=torch.float32)).numpy(), scaler_yo
                ).ravel()
            else:
                y_true = ys_val
                y_pred = inverse_normalize(
                    model(torch.tensor(X_val_s, dtype=torch.float32)).numpy(), scaler_ys
                ).ravel()
        r2 = compute_r2(y_true, y_pred)
        rmse = compute_rmse(y_true, y_pred)
        print(f"  {name:20s}: R²={r2:.4f}, RMSE={rmse:.4f}")

    return models, scalers, histories


def load_models(model_dir=MODEL_DIR):
    """Load trained models and scalers from disk."""
    models = {}
    for name in ["time_constant", "overshoot", "settling_time"]:
        arch = {"time_constant": ARCH_TIME_CONSTANT,
                "overshoot": ARCH_OVERSHOOT,
                "settling_time": ARCH_SETTLING_TIME}[name]
        model = build_mlp(arch)
        model.load_state_dict(torch.load(
            os.path.join(model_dir, f"dnn_{name}.pt"), weights_only=True
        ))
        model.eval()
        models[name] = model

    scalers = {}
    for key in ["X", "yt", "yo", "ys"]:
        path = os.path.join(model_dir, f"scaler_{key}.pkl")
        if os.path.exists(path):
            scalers[key] = joblib.load(path)

    return models, scalers


def predict_metrics(models, scalers, X):
    """
    Predict (time_constant, overshoot, settling_time) for input array X.

    Args:
        models: dict of 3 DNN models
        scalers: dict with 'X', 'yt', 'yo', 'ys'
        X: numpy array [N, 4] = [Kp, Ki, diameter, speed]

    Returns:
        time_constant, overshoot, settling_time: numpy arrays [N]
    """
    X_norm = scalers["X"].transform(X)
    X_t = torch.tensor(X_norm, dtype=torch.float32)

    with torch.no_grad():
        tc_norm = models["time_constant"](X_t).numpy()
        os_norm = models["overshoot"](X_t).numpy()
        st_norm = models["settling_time"](X_t).numpy()

    tc = scalers["yt"].inverse_transform(tc_norm).ravel()
    os_pct = scalers["yo"].inverse_transform(os_norm).ravel()
    st = scalers["ys"].inverse_transform(st_norm).ravel()

    # Clamp outputs to physically meaningful ranges
    tc = np.clip(tc, 0.01, None)
    os_pct = np.clip(os_pct, 0.0, 100.0)
    st = np.clip(st, 0.01, None)

    return tc, os_pct, st
