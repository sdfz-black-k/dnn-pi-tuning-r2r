"""
Weighted performance cost function for PI parameter optimization.

Score = w1·τ_norm + w2·OS%_norm + w3·ts_norm

Weights determined by inverse normalization method (Ali et al. 2025):
V_i = 1 / range_i, W_i = V_i / ΣV_j

For 6μm thin film, hard constraints added to prevent film tearing.
"""
import numpy as np

from config import OS_MAX, TS_MAX, OS_PENALTY


def compute_ranges(time_constants, overshoots, settling_times):
    """
    Compute observed ranges for each metric.

    Returns:
        ranges: dict with keys 'time_constant', 'overshoot', 'settling_time'
    """
    return {
        "time_constant": np.max(time_constants) - np.min(time_constants),
        "overshoot": np.max(overshoots) - np.min(overshoots),
        "settling_time": np.max(settling_times) - np.min(settling_times),
    }


def compute_weights(ranges):
    """
    Compute weight factors using inverse normalization.

    Args:
        ranges: dict with metric ranges

    Returns:
        weights: dict with same keys
    """
    V = {k: 1.0 / v for k, v in ranges.items() if v > 0}
    V_sum = sum(V.values())
    weights = {k: v / V_sum for k, v in V.items()}
    return weights


def minmax_normalize(values, vmin, vmax):
    """Min-max normalize to [0, 1]."""
    if vmax - vmin < 1e-10:
        return np.zeros_like(values)
    return (values - vmin) / (vmax - vmin)


def compute_score(time_constant, overshoot, settling_time,
                  weights, ranges):
    """
    Compute weighted performance score for one or more (Kp, Ki) combinations.

    Args:
        time_constant, overshoot, settling_time: arrays or scalars
        weights: dict with weight factors
        ranges: dict with metric ranges

    Returns:
        score: array or scalar (lower is better)
    """
    tc_min, tc_max = np.min(time_constant), np.max(time_constant)
    os_min, os_max = np.min(overshoot), np.max(overshoot)
    st_min, st_max = np.min(settling_time), np.max(settling_time)

    tc_norm = minmax_normalize(time_constant, tc_min, tc_max) if tc_max > tc_min else 0
    os_norm = minmax_normalize(overshoot, os_min, os_max) if os_max > os_min else 0
    st_norm = minmax_normalize(settling_time, st_min, st_max) if st_max > st_min else 0

    score = (weights["time_constant"] * tc_norm +
             weights["overshoot"] * os_norm +
             weights["settling_time"] * st_norm)

    # Hard constraints for 6μm film protection
    score = np.where(overshoot > OS_MAX, score + OS_PENALTY, score)
    score = np.where(settling_time > TS_MAX, score + OS_PENALTY, score)
    # Penalize negative overshoot (physical impossibility or data error)
    score = np.where(overshoot < 0, score + OS_PENALTY, score)

    return score


def compute_score_single(tc, os_pct, st, weights, ranges):
    """Convenience wrapper for single (Kp,Ki) evaluation."""
    tc_a = np.atleast_1d(np.asarray(tc, dtype=float))
    os_a = np.atleast_1d(np.asarray(os_pct, dtype=float))
    st_a = np.atleast_1d(np.asarray(st, dtype=float))
    return compute_score(tc_a, os_a, st_a, weights, ranges)[0]
