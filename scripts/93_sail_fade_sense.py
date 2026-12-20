"""Football-sense audit of slot-sail and red-zone fade traces.

A y-only break is not used. Stem heading is measured over the first second
after onset. Time-to-5 is compared with a 25-degree heading-change break.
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
DRILLS = ("SLOT_SAIL_ROUTE_RIGHT", "RED_ZONE_FADE_RIGHT")


def heading(dx, dy):
    return float(np.arctan2(dy, dx))


def event_row(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = pd.to_numeric(d.s, errors="coerce").to_numpy(float)
    x = pd.to_numeric(d.x, errors="coerce").to_numpy(float)
    y = pd.to_numeric(d.y, errors="coerce").to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    t5i = int(t5[0]) if t5.size else None
    j = min(onset + 10, len(d) - 1)
    dx = float(x[j] - x[onset])
    dy = float(y[j] - y[onset])
    stem_h = heading(dx, dy) if (dx or dy) else 0.0
    brk = np.nan
    for i in range(onset + 10, max(onset + 10, len(d) - 5)):
        h = heading(float(x[i + 5] - x[i]), float(y[i + 5] - y[i]))
        dang = abs((h - stem_h + np.pi) % (2 * np.pi) - np.pi)
        if dang >= np.deg2rad(25):
            brk = 0.1 * (i - onset)
            break
    return {
        "draft_year": int(d.draft_year.iloc[0]),
        "duration": 0.1 * (len(d) - 1),
        "t5": np.nan if t5i is None else 0.1 * t5i,
        "abs_dy_1s": abs(dy),
        "heading_deg": float(np.degrees(stem_h)),
        "break_s": brk,
        "t5_before_break": np.nan if t5i is None or not np.isfinite(brk) else float((0.1 * t5i) < brk),
        "reach5": t5i is not None,
    }


def summarize(events: pd.DataFrame) -> dict:
    years = {}
    for year, g in events.groupby("draft_year"):
        years[str(int(year))] = {
            "n": int(len(g)),
            "median_duration": float(g.duration.median()),
            "median_t5": float(g.t5.median()),
            "median_abs_dy_1s": float(g.abs_dy_1s.median()),
            "median_heading": float(g.heading_deg.median()),
            "median_break": float(g.break_s.median()) if g.break_s.notna().any() else None,
            "share_dy_gt_0_5": float((g.abs_dy_1s > 0.5).mean()),
            "t5_before_break": float(g.t5_before_break.mean()) if g.t5_before_break.notna().any() else None,
        }
    return {
        "n": int(len(events)),
        "reach5": float(events.reach5.mean()),
        "median_t5": float(events.t5.median()),
        "t5_iqr": float(events.t5.quantile(0.75) - events.t5.quantile(0.25)),
        "median_abs_dy_1s": float(events.abs_dy_1s.median()),
        "share_dy_gt_0_5": float((events.abs_dy_1s > 0.5).mean()),
        "median_heading": float(events.heading_deg.median()),
        "median_break": float(events.break_s.median()) if events.break_s.notna().any() else None,
        "share_with_break": float(events.break_s.notna().mean()),
        "t5_before_break": float(events.t5_before_break.mean()) if events.t5_before_break.notna().any() else None,
        "years": years,
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER")].copy()
    report = {}
    for drill in DRILLS:
        rows = [event_row(g) for _, g in tracking[tracking.drill_name.eq(drill)].groupby("event_id")]
        report[drill] = summarize(pd.DataFrame(rows))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
