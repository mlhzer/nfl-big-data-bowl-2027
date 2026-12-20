"""Football-sense audit of WR SLANT_ROUTE_LEFT.

Locked from traces: onset is the first frame at or above 1 yd/s. A stem break
is the first frame at least 1.0 yard from onset y. Time-to-5 is compared with
that break. 2025 clip length is reported as structure.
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
DRILL = "SLANT_ROUTE_LEFT"


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = pd.to_numeric(d.s, errors="coerce").to_numpy(float)
    x = pd.to_numeric(d.x, errors="coerce").to_numpy(float)
    y = pd.to_numeric(d.y, errors="coerce").to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    t5_i = onset + int(t5[0]) if t5.size else None
    br = np.where(np.abs(y - y[onset]) >= 1.0)[0]
    br_i = int(br[0]) if br.size else None
    y_at_t5 = float(abs(y[t5_i] - y[onset])) if t5_i is not None else np.nan
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "draft_year": int(d.draft_year.iloc[0]),
        "duration_s": float((len(s) - 1) * 0.1),
        "start_speed": float(s[0]),
        "onset_s": float(onset * 0.1),
        "onset_time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "break_s": float(br_i * 0.1) if br_i is not None else np.nan,
        "t5_before_break": bool(t5_i is not None and br_i is not None and t5_i < br_i),
        "y_at_t5": y_at_t5,
        "x_at_t5": float(abs(x[t5_i] - x[onset])) if t5_i is not None else np.nan,
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "x_range": float(np.nanmax(x) - np.nanmin(x)),
        "y_range": float(np.nanmax(y) - np.nanmin(y)),
        "peak_speed": float(np.nanmax(s)),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_type == "SKILL_DRILLS_WR")
        & (tracking.drill_name == DRILL)
    ]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    pair = events[["onset_time_to_5", "break_s"]].dropna()
    rho = None
    if len(pair) >= 8:
        rho = float(spearmanr(pair.onset_time_to_5, pair.break_s)[0])
    years = {
        str(int(year)): {
            "n": int(len(g)),
            "median_duration_s": float(g.duration_s.median()),
            "median_onset_time_to_5": float(g.onset_time_to_5.median()),
            "median_break_s": float(g.break_s.median()),
            "share_t5_before_break": float(g.t5_before_break.mean()),
            "median_y_at_t5": float(g.y_at_t5.median()),
            "median_y_range": float(g.y_range.median()),
        }
        for year, g in events.groupby("draft_year")
    }
    report = {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "median_duration_s": float(events.duration_s.median()),
        "median_start_speed": float(events.start_speed.median()),
        "median_onset_s": float(events.onset_s.median()),
        "median_onset_time_to_5": float(events.onset_time_to_5.median()),
        "median_break_s": float(events.break_s.median()),
        "share_t5_before_break": float(events.t5_before_break.mean()),
        "median_y_at_t5": float(events.y_at_t5.median()),
        "median_x_at_t5": float(events.x_at_t5.median()),
        "t5_vs_break_rho": rho,
        "share_late_peak": float(events.late_peak.mean()),
        "median_x_range": float(events.x_range.median()),
        "median_y_range": float(events.y_range.median()),
        "median_peak_speed": float(events.peak_speed.median()),
        "years": years,
        "note": "SLANT_ROUTE_LEFT time-to-5 is compared with the 1.0-yard y-break. 2025 clip length is structure only.",
    }
    with open(OUT / "slant_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
