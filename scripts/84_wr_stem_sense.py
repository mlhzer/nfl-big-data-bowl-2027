"""Football-sense audit of remaining WR route clocks.

Locked from traces: onset is the first frame at or above 1 yd/s. A stem break
is the first frame at least 1.0 yard from onset y. Time-to-5 is compared with
that break. No outcome recut is made from these shares.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
ROUTES = [
    "GO_ROUTE_RIGHT",
    "DAGGER_ROUTE_LEFT",
    "POST_CORNER_ROUTE_RIGHT",
    "POST_CORNER_ROUTE_LEFT",
    "SPEED_OUT_ROUTE_LEFT",
    "SPEED_OUT_LEFT",
    "SLOT_STRIKE_ROUTE_LEFT",
    "SLOT_SAIL_ROUTE_RIGHT",
    "RED_ZONE_FADE_RIGHT",
    "COMEBACK_ROUTE_RIGHT",
    "CURL_ROUTE_RIGHT",
]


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
    return {
        "draft_year": int(d.draft_year.iloc[0]),
        "duration_s": float((len(s) - 1) * 0.1),
        "onset_time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "break_s": float(br_i * 0.1) if br_i is not None else np.nan,
        "t5_before_break": bool(t5_i is not None and (br_i is None or t5_i < br_i)),
        "y_at_t5": float(abs(y[t5_i] - y[onset])) if t5_i is not None else np.nan,
        "x_at_t5": float(abs(x[t5_i] - x[onset])) if t5_i is not None else np.nan,
        "y_range": float(np.nanmax(y) - np.nanmin(y)),
        "x_range": float(np.nanmax(x) - np.nanmin(x)),
    }


def summarize(events: pd.DataFrame) -> dict:
    years = {
        str(int(year)): {
            "n": int(len(g)),
            "median_duration_s": float(g.duration_s.median()),
            "share_t5_before_break": float(g.t5_before_break.mean()),
            "median_onset_time_to_5": float(g.onset_time_to_5.median()),
            "median_break_s": float(g.break_s.median()),
        }
        for year, g in events.groupby("draft_year")
    }
    return {
        "n_events": int(len(events)),
        "median_duration_s": float(events.duration_s.median()),
        "median_onset_time_to_5": float(events.onset_time_to_5.median()),
        "median_break_s": float(events.break_s.median()),
        "share_t5_before_break": float(events.t5_before_break.mean()),
        "median_y_at_t5": float(events.y_at_t5.median()),
        "median_x_at_t5": float(events.x_at_t5.median()),
        "median_y_range": float(events.y_range.median()),
        "median_x_range": float(events.x_range.median()),
        "years": years,
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_type == "SKILL_DRILLS_WR")]
    report = {}
    for drill in ROUTES:
        sub = tracking[tracking.drill_name == drill]
        if sub.empty:
            report[drill] = {"n_events": 0}
            continue
        events = pd.DataFrame([clocks(g) for _, g in sub.groupby("event_id")])
        report[drill] = summarize(events)
    report["note"] = "WR time-to-5 is compared with the 1.0-yard y-break. Shares are structure only."
    with open(OUT / "wr_stem_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
