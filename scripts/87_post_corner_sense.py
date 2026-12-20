"""Football-sense audit of WR post-corner traces.

Locks clocks from drill structure before any outcome link. Time-to-5 is
onset-aligned. The heading-change break is a companion, not a recut primary.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
DRILLS = ("POST_CORNER_ROUTE_LEFT", "POST_CORNER_ROUTE_RIGHT")


def heading(dx: float, dy: float) -> float:
    return float(np.arctan2(dy, dx))


def event_row(g: pd.DataFrame) -> dict:
    g = g.sort_values("time")
    s = pd.to_numeric(g.s, errors="coerce").to_numpy(float)
    y = pd.to_numeric(g.y, errors="coerce").to_numpy(float)
    x = pd.to_numeric(g.x, errors="coerce").to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    t5i = int(t5[0]) if t5.size else None
    j = min(onset + 10, len(g) - 1)
    dx = float(x[j] - x[onset])
    dy = float(y[j] - y[onset])
    stem_h = heading(dx, dy) if (dx or dy) else 0.0
    brk = None
    for i in range(onset + 10, max(onset + 10, len(g) - 5)):
        h = heading(float(x[i + 5] - x[i]), float(y[i + 5] - y[i]))
        dang = abs((h - stem_h + np.pi) % (2 * np.pi) - np.pi)
        if dang >= np.deg2rad(25):
            brk = i
            break
    return {
        "nfl_id": int(g.nfl_id.iloc[0]),
        "draft_year": int(g.draft_year.iloc[0]),
        "drill": str(g.drill_name.iloc[0]),
        "duration": 0.1 * (len(g) - 1),
        "t5": np.nan if t5i is None else 0.1 * t5i,
        "abs_dy_1s": abs(dy),
        "dx_1s": dx,
        "heading_deg": float(np.degrees(stem_h)),
        "break_s": np.nan if brk is None else 0.1 * (brk - onset),
        "t5_before_break": np.nan if t5i is None or brk is None else float((onset + t5i) < brk),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_name.isin(DRILLS)].copy()
    rows = [event_row(g) for _, g in tracking.groupby("event_id")]
    events = pd.DataFrame(rows)
    print("events", len(events), "players", events.nfl_id.nunique())
    for drill, g in events.groupby("drill"):
        print("\n", drill, "n", len(g))
        print("reach5", float(g.t5.notna().mean()))
        print(
            "median t5",
            round(float(g.t5.median()), 3),
            "median |dy| 1s",
            round(float(g.abs_dy_1s.median()), 3),
            "median heading",
            round(float(g.heading_deg.median()), 2),
        )
        print(
            "median break",
            round(float(g.break_s.median()), 3),
            "share with break",
            round(float(g.break_s.notna().mean()), 3),
            "t5 before break",
            round(float(g.t5_before_break.mean()), 3),
        )
        print(g.groupby("draft_year")[["duration", "t5", "abs_dy_1s", "heading_deg", "break_s"]].median().round(3))
        print("year t5 before break", g.groupby("draft_year").t5_before_break.mean().round(3).to_dict())
        print(
            "year |dy|1s>0.5",
            g.groupby("draft_year").abs_dy_1s.apply(lambda s: float((s > 0.5).mean())).round(3).to_dict(),
        )


if __name__ == "__main__":
    main()
