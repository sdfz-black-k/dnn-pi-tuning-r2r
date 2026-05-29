"""
Configuration parameters for DNN-based PI gain scheduling in R2R tension control.
Application: 6μm thin film, 1km per roll, no floating roller, high precision.
"""

# ============================================================
# Operating Condition Ranges
# ============================================================
DIAMETER_CORE = 76.0          # mm, empty core diameter
DIAMETER_FULL = 182.0         # mm, full roll diameter (4km film at 6μm)
FILM_THICKNESS = 0.006        # mm = 6μm
FILM_LENGTH = 1000.0          # m, film length per roll

SPEED_MIN = 1.0               # m/s
SPEED_MAX = 10.0              # m/s

# ============================================================
# PI Parameter Search Space
# ============================================================
KP_MIN = 0.5                  # proportional gain min
KP_MAX = 15.0                 # proportional gain max
KP_STEP_SEARCH = 0.2          # step for grid search

KI_MIN = 5.0                  # integral gain min
KI_MAX = 400.0                # integral gain max
KI_STEP_SEARCH = 5.0          # step for grid search

# ============================================================
# Grid Schedule Table Resolution
# ============================================================
N_DIAMETER_GRID = 10          # number of diameter grid points
N_SPEED_GRID = 8              # number of speed grid points

# ============================================================
# Performance Constraints (6μm film — fragile)
# ============================================================
OS_MAX = 20.0                 # max overshoot % allowed
TS_MAX = 3.0                  # max settling time allowed (s)
OS_PENALTY = 1e6              # penalty for exceeding constraints

# ============================================================
# DNN Training Parameters
# ============================================================
DNN_EPOCHS = 1000
DNN_BATCH_SIZE = 32
DNN_LR_INITIAL = 0.005
DNN_LR_DECAY_RATE = 0.95      # per 100 epochs
DNN_DROPOUT = 0.1
DNN_VAL_SPLIT = 0.2
DNN_R2_TARGET = 0.95

# DNN Architectures (per paper's validated configs)
# Notation: [input_dim, ...hidden_layers..., output_dim]
ARCH_TIME_CONSTANT = [4, 64, 1]
ARCH_OVERSHOOT = [4, 64, 64, 1]
ARCH_SETTLING_TIME = [4, 32, 32, 1]

# ============================================================
# Bumpless Transfer
# ============================================================
CONTROL_PERIOD = 0.001        # s, 1ms
TAU_FILTER = 0.1              # s, first-order filter time constant

# ============================================================
# Tension Controller Reference
# ============================================================
TENSION_SETPOINT = 5.0        # N (typical for 6μm film, adjust per actual)
TENSION_STEP_LOW = 3.0        # N, step test lower bound
TENSION_STEP_HIGH = 7.0       # N, step test upper bound

# ============================================================
# File Paths
# ============================================================
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

for d in [OUTPUT_DIR, DATA_DIR, MODEL_DIR, TABLE_DIR]:
    os.makedirs(d, exist_ok=True)
