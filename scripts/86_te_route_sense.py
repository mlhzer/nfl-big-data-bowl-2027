"""Football-sense audit of remaining TE routes.

Locked from traces: onset is the first frame at or above 1 yd/s. Time-to-5
and a 1.0-yard y-break are reported as structure. Small samples stay unranked.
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
    "CORNER_ROUTE",
    "IN_ROUTE_LEFT",
    "FLAT_ROUTE_LEFT",
    "HOOK_ROUTE_RIGHT",
    "WHEEL_ROUTE_LEFT",
    "END_ZONE_FADE_RIGHT",
    "OVER_SHOULDER_ADJUST",
    "OVER_THE_SHOULDER_ADJUST",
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
        "start_speed": float(s[0]),
        "onset_time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "hit_5": bool(t5.size),
        "break_s": float(br_i * 0.1) if br_i is not None else np.nan,
        "t5_before_break": bool(t5_i is not None and (br_i is None or t5_i < br_i)),
        "y_at_t5": float(abs(y[t5_i] - y[onset])) if t5_i is not None else np.nan,
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "peak_speed": float(np.nanmax(s)),
        "y_range": float(np.nanmax(y) - np.nanmin(y)),
        "x_range": float(np.nanmax(x) - np.nanmin(x)),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_type == "SKILL_DRILLS_TE")]
    report = {}
    for drill in ROUTES:
        sub = tracking[tracking.drill_name == drill]
        if sub.empty:
            report[drill] = {"n_events": 0}
            continue
        events = pd.DataFrame([clocks(g) for _, g in sub.groupby("event_id")])
        report[drill] = {
            "n_events": int(len(events)),
            "n_players": int(sub.nfl_id.nunique()),
            "years": sorted(int(y) for y in events.draft_year.unique()),
            "median_duration_s": float(events.duration_s.median()),
            "median_onset_time_to_5": float(events.onset_time_to_5.median()),
            "share_hit_5": float(events.hit_5.mean()),
            "share_t5_before_break": float(events.t5_before_break.mean()),
            "median_y_at_t5": float(events.y_at_t5.median()),
            "median_break_s": float(events.break_s.median()),
            "share_late_peak": float(events.late_peak.mean()),
            "median_peak_speed": float(events.peak_speed.median()),
            "median_y_range": float(events.y_range.median()),
            "median_x_range": float(events.x_range.median()),
        }
    report["note"] = "TE route clocks are structure only. Samples stay too small for a ranking."
    with open(OUT / "te_route_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
