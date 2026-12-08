"""Fixed benefit/cost normalization and saturation operators (Eqs. 36-38, 75-77)."""

from __future__ import annotations

import numpy as np


def sat(x: float | np.ndarray) -> float | np.ndarray:
    """Clamping operator sat(x) into [0, 1] (Eqs. 38, 77)."""
    if isinstance(x, np.ndarray):
        return np.clip(x, 0.0, 1.0)
    val = float(x)
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def normalize_benefit(x: float | np.ndarray, x_min: float, x_max: float) -> float | np.ndarray:
    """Benefit-type normalization N^+(x) (Eqs. 36, 75). Higher raw x -> higher score."""
    if x_max <= x_min:
        raise ValueError(f"Degenerate normalization bounds: x_max ({x_max}) <= x_min ({x_min})")
    return sat((x - x_min) / (x_max - x_min))


def normalize_cost(x: float | np.ndarray, x_min: float, x_max: float) -> float | np.ndarray:
    """Cost-type normalization N^-(x) (Eqs. 37, 76). Higher raw x -> lower score."""
    if x_max <= x_min:
        raise ValueError(f"Degenerate normalization bounds: x_max ({x_max}) <= x_min ({x_min})")
    if isinstance(x, np.ndarray):
        out = 1.0 - sat((x - x_min) / (x_max - x_min))
        # Non-finite cost (e.g. inf H2 norm for unstable system) saturates to 0
        return np.where(np.isfinite(x), out, 0.0)
    val = float(x)
    if not np.isfinite(val):
        return 0.0
    return float(1.0 - sat((val - x_min) / (x_max - x_min)))
