"""Football-sense audit of the unfrozen OL pass-pro time-to-2 clock.

Locked from traces: the drill is a lateral mirror, then a late finish. Time-to-2
is a clean first-kick clock only when speed stays at or above 1 yd/s from onset
until the first 2 yd/s frame. If speed falls back below 1 yd/s first, the clock
waits for a later shuffle cycle.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
MIRROR = {"PASS_PRO_MIRROR_DRILL", "PASS_PRO-MIRROR_DRILL"}
OL_POS = {"T", "G", "C"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    if not np.isfinite(rho):
        return {"n": int(len(d)), "rho": None, "p": None}
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    post = s[onset:]
    t2 = np.where(post >= 2.0)[0]
    t2i = int(t2[0]) if t2.size else None
    dropped = False
    if t2i is not None and t2i > 0:
        dropped = bool(np.any(post[:t2i] < 1.0))
    first_peak = float(np.nanmax(post[: min(len(post), 11)])) if len(post) else np.nan
    finish = int(np.nanargmax(s))
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "draft_year": int(d.draft_year.iloc[0]),
        "time_to_2": float(t2i * 0.1) if t2i is not None else np.nan,
        "dropped_before_t2": dropped,
        "first_second_peak": first_peak,
        "x_range": float(np.nanmax(x) - np.nanmin(x)),
        "y_range": float(np.nanmax(y) - np.nanmin(y)),
        "peak_time": float(finish * 0.1),
        "duration_s": float((len(s) - 1) * 0.1),
        "late_peak": bool(finish * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "first_kick_reaches_2": bool(np.isfinite(first_peak) and first_peak >= 2.0),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & tracking.drill_name.isin(MIRROR)]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    board = outcomes.merge(events.drop(columns=["draft_year"]), on="nfl_id", how="inner")
    board = board[(board.combine_position == "OL") & (board.pass_block_snaps.fillna(0) >= 40)].copy()
    clean = board[~board.dropped_before_t2]
    dirty = board[board.dropped_before_t2]
    report = {
        "n_events": int(len(events)),
        "median_x_range": float(events.x_range.median()),
        "median_y_range": float(events.y_range.median()),
        "share_late_peak": float(events.late_peak.mean()),
        "share_dropped_before_t2": float(events.dropped_before_t2.mean()),
        "share_first_kick_reaches_2": float(events.first_kick_reaches_2.mean()),
        "median_time_to_2": float(events.time_to_2.median()),
        "median_time_to_2_if_dropped": float(events.loc[events.dropped_before_t2, "time_to_2"].median()),
        "median_time_to_2_if_clean": float(events.loc[~events.dropped_before_t2, "time_to_2"].median()),
        "share_t2_after_2s": float((events.time_to_2 > 2.0).mean()),
        "years_drop_share": {str(int(y)): float(g.dropped_before_t2.mean()) for y, g in events.groupby("draft_year")},
        "n": int(len(board)),
        "t2_sack": pair(board, "time_to_2", "sack_rate"),
        "first_peak_sack": pair(board, "first_second_peak", "sack_rate"),
        "clean_n": int(len(clean)),
        "dirty_n": int(len(dirty)),
        "clean_t2_sack": pair(clean, "time_to_2", "sack_rate"),
        "dirty_t2_sack": pair(dirty, "time_to_2", "sack_rate", min_n=6),
        "years_t2_sack": {str(int(y)): pair(g, "time_to_2", "sack_rate", min_n=6) for y, g in board.groupby("draft_year")},
        "note": "A drop below 1 yd/s before time-to-2 means the clock is waiting on a later shuffle cycle. Do not recut the locked board after seeing outcomes.",
    }
    with open(OUT / "pass_pro_football_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
