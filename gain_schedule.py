"""
2D Gain Schedule Table with bilinear interpolation.

Given real-time (diameter, speed), look up optimal (Kp, Ki) from the
pre-computed gain schedule table using bilinear interpolation for
smooth transitions across grid boundaries.

Also implements real-time diameter estimation from encoder angle.
"""
import numpy as np

from config import DIAMETER_CORE, FILM_THICKNESS


def estimate_diameter(theta_rad, d_core=DIAMETER_CORE, h=FILM_THICKNESS):
    """
    Estimate current roll diameter from unwound angle.

    Derivation:
      Cross-sectional area of film on roll: π(d² - d_core²)/4 = L·h
      Unwound length: L = θ · d/2 (approximate using mean diameter)
      More precisely: d(t) = √(d_core² + (4/π)·θ·h·d(t)/2)
      Simplifying with small-thickness assumption:
        d(t) = √(d_core² + 4θ·h·d_avg/π)

    For incremental encoder:
      ΔL = Δθ · d/2 (exact, arc length)
      d(t) = √(d_core² - 4ΔL·h/π) for unwinding (decreasing)

    Args:
        theta_rad: cumulative unwound angle in radians
        d_core: core diameter in mm
        h: film thickness in mm

    Returns:
        d: current diameter in mm
    """
    # Cumulative unwound length L (approximate)
    # L = θ · d_avg / 2, d_avg ≈ (d_core + d)/2
    # Solving: d² = d_core² - 4·h·L/π
    # Using iterative approximation:
    d_guess = d_core
    for _ in range(3):
        L = theta_rad * (d_core + d_guess) / 4.0  # mm
        d_new = np.sqrt(max(d_core**2 - 4.0 * h * L / np.pi, d_core**2 * 0.3))
        d_guess = d_new
    return d_guess


def estimate_diameter_from_length(unwound_length_m, d_core=DIAMETER_CORE,
                                  h=FILM_THICKNESS):
    """
    Direct diameter estimation from unwound length.
    Used when length measurement is available.

    d = √(d_core² - 4·h·L/π)

    Args:
        unwound_length_m: unwound film length in meters
        d_core: core diameter in mm
        h: film thickness in mm

    Returns:
        d: current diameter in mm
    """
    L_mm = unwound_length_m * 1000.0  # convert to mm
    d_sq = d_core**2 - 4.0 * h * L_mm / np.pi
    return np.sqrt(max(d_sq, d_core**2 * 0.15))


def bilinear_interpolate(d, v, d_grid, v_grid, table):
    """
    Bilinear interpolation on a 2D table.

    Args:
        d: current diameter (mm)
        v: current speed (m/s)
        d_grid: 1D array of diameter grid points
        v_grid: 1D array of speed grid points
        table: 2D array [n_d, n_v] of values to interpolate

    Returns:
        interpolated value
    """
    d = np.clip(d, d_grid[0], d_grid[-1])
    v = np.clip(v, v_grid[0], v_grid[-1])

    i = np.searchsorted(d_grid, d) - 1
    j = np.searchsorted(v_grid, v) - 1
    i = np.clip(i, 0, len(d_grid) - 2)
    j = np.clip(j, 0, len(v_grid) - 2)

    d1, d2 = d_grid[i], d_grid[i + 1]
    v1, v2 = v_grid[j], v_grid[j + 1]

    q11 = table[i, j]
    q12 = table[i, j + 1]
    q21 = table[i + 1, j]
    q22 = table[i + 1, j + 1]

    # Interpolate in d direction
    t_d = (d - d1) / (d2 - d1) if d2 != d1 else 0
    r1 = q11 + t_d * (q21 - q11)
    r2 = q12 + t_d * (q22 - q12)

    # Interpolate in v direction
    t_v = (v - v1) / (v2 - v1) if v2 != v1 else 0
    return r1 + t_v * (r2 - r1)


def lookup_gains(d, v, gain_table):
    """
    Look up optimal (Kp, Ki) for given (d, v) using bilinear interpolation.

    Args:
        d: current diameter (mm)
        v: current speed (m/s)
        gain_table: dict with 'd_grid', 'v_grid', 'kp_table', 'ki_table'

    Returns:
        (Kp, Ki) tuple
    """
    kp = bilinear_interpolate(d, v, gain_table["d_grid"],
                              gain_table["v_grid"], gain_table["kp_table"])
    ki = bilinear_interpolate(d, v, gain_table["d_grid"],
                              gain_table["v_grid"], gain_table["ki_table"])
    return float(kp), float(ki)
