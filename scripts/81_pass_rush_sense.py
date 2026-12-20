"""Football-sense audit of DL PASS_RUSH_DRILL.

Locked from traces: clips start near rest, then run a curved rush. Time-to-5
is the first crossing of 5 yd/s after onset at 1 yd/s. Late-peak share is
reported with clip duration because the clips are short.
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
DRILL = "PASS_RUSH_DRILL"


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = pd.to_numeric(d.s, errors="coerce").to_numpy(float)
    x = pd.to_numeric(d.x, errors="coerce").to_numpy(float)
    y = pd.to_numeric(d.y, errors="coerce").to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    end = min(onset + 10, len(s) - 1)
    t5 = np.where(s[onset:] >= 5.0)[0]
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "draft_year": int(d.draft_year.iloc[0]),
        "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
        "duration_s": float((len(s) - 1) * 0.1),
        "start_speed": float(s[0]),
        "onset_s": float(onset * 0.1),
        "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])),
        "onset_time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "x_range": float(np.nanmax(x) - np.nanmin(x)),
        "y_range": float(np.nanmax(y) - np.nanmin(y)),
        "path_yd": float(np.nansum(np.hypot(np.diff(x), np.diff(y)))),
        "peak_speed": float(np.nanmax(s)),
        "hit_5": bool(t5.size),
    }


def reliability(events: pd.DataFrame, col: str) -> dict:
    rows = []
    for _, g in events.sort_values("attempt").groupby("nfl_id"):
        if len(g) >= 2 and g[col].notna().sum() >= 2:
            rows.append({"a": float(g[col].iloc[0]), "b": float(g[col].iloc[1])})
    if len(rows) < 8:
        return {"n": int(len(rows)), "rho": None, "p": None}
    rho, p = spearmanr(pd.DataFrame(rows).a, pd.DataFrame(rows).b)
    return {"n": int(len(rows)), "rho": float(rho), "p": float(p)}


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_type == "SKILL_DRILLS_DL")
        & (tracking.drill_name == DRILL)
    ]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    years = {
        str(int(year)): {
            "n": int(len(g)),
            "median_duration_s": float(g.duration_s.median()),
            "median_onset_s": float(g.onset_s.median()),
            "median_onset_time_to_5": float(g.onset_time_to_5.median()),
            "median_disp_1s": float(g.disp_1s.median()),
            "median_path_yd": float(g.path_yd.median()),
        }
        for year, g in events.groupby("draft_year")
    }
    report = {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "median_duration_s": float(events.duration_s.median()),
        "median_start_speed": float(events.start_speed.median()),
        "median_onset_s": float(events.onset_s.median()),
        "median_disp_1s": float(events.disp_1s.median()),
        "median_onset_time_to_5": float(events.onset_time_to_5.median()),
        "share_hit_5": float(events.hit_5.mean()),
        "share_late_peak": float(events.late_peak.mean()),
        "median_x_range": float(events.x_range.median()),
        "median_y_range": float(events.y_range.median()),
        "median_path_yd": float(events.path_yd.median()),
        "median_peak_speed": float(events.peak_speed.median()),
        "attempt_reliability_time_to_5": reliability(events, "onset_time_to_5"),
        "attempt_reliability_disp_1s": reliability(events, "disp_1s"),
        "years": years,
        "note": "PASS_RUSH_DRILL is a short curved rush from rest. Time-to-5 is an early rush clock. Late-peak share is high because clips last about 4.4 s.",
    }
    with open(OUT / "pass_rush_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
