"""Shared kinematic quantities for Combine and game tracking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bdb2027.angles import heading_change_deg

DT = 0.1  # 10 Hz


def path_length_yards(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    step = np.hypot(np.diff(x), np.diff(y))
    step = np.clip(step, 0.0, 2.0)  # clip rare teleports (~20 yd/s at 10 Hz)
    return float(np.nansum(step))


def peak_speed(s: np.ndarray) -> float:
    s = np.asarray(s, dtype=float)
    return float(np.nanmax(s)) if s.size else np.nan


def speed_at_distance(t: np.ndarray, s: np.ndarray, dist: np.ndarray, target_yd: float) -> float:
    """Linear interpolate speed at a cumulative path distance."""
    if dist.size == 0:
        return np.nan
    if target_yd <= dist[0]:
        return float(s[0])
    if target_yd >= dist[-1]:
        return float(s[-1])
    return float(np.interp(target_yd, dist, s))


def time_to_speed(t: np.ndarray, s: np.ndarray, thresh: float) -> float:
    hit = np.where(np.asarray(s) >= thresh)[0]
    if hit.size == 0:
        return np.nan
    return float(t[hit[0]] - t[0])


def burst_1s(s: np.ndarray) -> float:
    """Max speed gain over a 1.0 s window (10 frames)."""
    s = np.asarray(s, dtype=float)
    if s.size <= 10:
        return float(np.nanmax(s) - np.nanmin(s)) if s.size else np.nan
    gain = s[10:] - s[:-10]
    return float(np.nanmax(gain))


def peak_accel(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    return float(np.nanmax(a)) if a.size else np.nan


def peak_brake(a: np.ndarray) -> float:
    """Most negative acceleration (hardest brake)."""
    a = np.asarray(a, dtype=float)
    return float(np.nanmin(a)) if a.size else np.nan


def accel_smooth(s: np.ndarray, window: int = 3) -> np.ndarray:
    s = pd.Series(s, dtype=float)
    sm = s.rolling(window, center=True, min_periods=1).mean().to_numpy()
    a = np.gradient(sm, DT)
    return a


def summarize_trace(df: pd.DataFrame) -> dict:
    """Summarize one player drill or play trace. Expects columns x,y,s,a,dir and time order."""
    d = df.sort_values("time")
    x = d["x"].to_numpy(dtype=float)
    y = d["y"].to_numpy(dtype=float)
    s = d["s"].to_numpy(dtype=float)
    a = d["a"].to_numpy(dtype=float) if "a" in d.columns else accel_smooth(s)
    direc = d["dir"].to_numpy(dtype=float) if "dir" in d.columns else np.full(len(d), np.nan)
    t = np.arange(len(d), dtype=float) * DT
    if "time" in d.columns:
        ts = pd.to_datetime(d["time"], errors="coerce")
        if ts.notna().all() and len(ts) > 1:
            t = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()

    step = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    step[0] = 0.0
    step = np.clip(step, 0.0, 2.0)
    dist = np.cumsum(step)
    net = float(np.hypot(x[-1] - x[0], y[-1] - y[0])) if len(x) else 0.0
    plen = float(dist[-1]) if dist.size else 0.0
    hdg = heading_change_deg(direc, s, speed_floor=1.0)

    # First 10 yards / first second matter for get-off and 40-yd start.
    s_10yd = speed_at_distance(t, s, dist, 10.0)
    t_10yd = float(np.interp(10.0, dist, t)) if plen >= 10 else np.nan
    a_s = accel_smooth(s)

    return {
        "n_frames": int(len(d)),
        "duration_s": float(t[-1] - t[0]) if len(t) else 0.0,
        "path_yd": plen,
        "net_yd": net,
        "path_efficiency": (net / plen) if plen > 0.5 else np.nan,
        "peak_speed": peak_speed(s),
        "mean_speed": float(np.nanmean(s)) if s.size else np.nan,
        "speed_p90": float(np.nanpercentile(s, 90)) if s.size else np.nan,
        "peak_accel": peak_accel(a_s),
        "peak_brake": peak_brake(a_s),
        "burst_1s": burst_1s(s),
        "time_to_5yds": time_to_speed(t, s, 5.0),
        "time_to_8yds": time_to_speed(t, s, 8.0),
        "speed_at_10yd": s_10yd,
        "time_to_10yd": t_10yd,
        "max_heading_change": float(np.nanmax(hdg)) if np.isfinite(hdg).any() else np.nan,
        "mean_heading_change": float(np.nanmean(hdg)) if np.isfinite(hdg).any() else np.nan,
        "cod_events": int(np.nansum(hdg >= 25.0)),
        "start_speed": float(s[0]) if s.size else np.nan,
        "end_speed": float(s[-1]) if s.size else np.nan,
    }
