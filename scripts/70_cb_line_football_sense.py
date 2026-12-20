"""Football-sense audit of the CB LINE / LINE_DRILL clock.

Locked question from traces: is onset-aligned time-to-5 a straight-line
acceleration clock? A clip is straight at time-to-5 when |y| has moved less
than 1.0 yard from the median y of the first 1.5 s. The locked LINE clock is
onset-aligned.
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
DRILLS = {"LINE", "LINE_DRILL"}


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
    t5 = np.where(s[onset:] >= 5.0)[0]
    t5i = int(onset + t5[0]) if t5.size else None
    stem_y = float(np.nanmedian(y[: min(len(y), 16)]))
    y_range = float(np.nanmax(y) - np.nanmin(y))
    x_range = float(np.nanmax(x) - np.nanmin(x))
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "draft_year": int(d.draft_year.iloc[0]),
        "drill_name": str(d.drill_name.iloc[0]),
        "t5": float(t5[0] * 0.1) if t5.size else np.nan,
        "y_at_t5": float(abs(y[t5i] - stem_y)) if t5i is not None else np.nan,
        "x_at_t5": float(abs(x[t5i] - x[onset])) if t5i is not None else np.nan,
        "y_range": y_range,
        "x_range": x_range,
        "straight_at_t5": bool(t5i is not None and abs(y[t5i] - stem_y) < 1.0),
        "never_left_1yd_y": bool(y_range < 1.0),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & tracking.drill_name.astype(str).isin(DRILLS)]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    player = events.groupby("nfl_id")[["t5"]].mean().reset_index()
    cb = pd.read_csv(OUT / "cb_transition_players.csv").merge(player, on="nfl_id", how="left")
    board = cb.dropna(subset=["t5", "time_to_5yds", "coverage_epa"])
    report = {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "share_straight_at_t5": float(events.straight_at_t5.mean()),
        "share_never_left_1yd_y": float(events.never_left_1yd_y.mean()),
        "median_t5": float(events.t5.median()),
        "median_y_at_t5": float(events.y_at_t5.median()),
        "median_x_at_t5": float(events.x_at_t5.median()),
        "median_y_range": float(events.y_range.median()),
        "median_x_range": float(events.x_range.median()),
        "by_drill": events.groupby("drill_name")[["t5", "y_range", "x_range", "y_at_t5"]].median().to_dict(),
        "n_overlap": int(len(board)),
        "line_t5_vs_pedal_t5": pair(board, "t5", "time_to_5yds"),
        "line_t5_vs_epa": pair(board, "t5", "coverage_epa"),
        "note": "LINE / LINE_DRILL is a straight-line acceleration drill. time-to-5 is a stem clock.",
    }
    with open(OUT / "cb_line_football_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
