"""Angular helpers. Direction at near-zero speed is noise."""

from __future__ import annotations

import numpy as np


def wrap_deg(delta: np.ndarray | float) -> np.ndarray:
    """Wrap degree differences into [-180, 180]."""
    d = np.asarray(delta, dtype=float)
    return (d + 180.0) % 360.0 - 180.0


def heading_change_deg(dir_deg: np.ndarray, speed: np.ndarray, speed_floor: float = 1.0) -> np.ndarray:
    """Absolute heading change between consecutive frames, masked when slow."""
    d = np.asarray(dir_deg, dtype=float)
    s = np.asarray(speed, dtype=float)
    out = np.full(d.shape, np.nan, dtype=float)
    if d.size < 2:
        return out
    delta = np.abs(wrap_deg(np.diff(d)))
    fast = (s[1:] >= speed_floor) & (s[:-1] >= speed_floor)
    out[1:] = np.where(fast, delta, np.nan)
    return out
