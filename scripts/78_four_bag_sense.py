"""Football-sense audit of FOUR_BAG_AGILITY_DRILL.

Locked from traces: peak speed is a late finish after bag work. A clip that
starts already above 2 yd/s is truncated at the open.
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
DRILL = "FOUR_BAG_AGILITY_DRILL"


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    return {
        "draft_year": int(d.draft_year.iloc[0]),
        "duration_s": float((len(s) - 1) * 0.1),
        "start_speed": float(s[0]),
        "start_above_2": bool(s[0] >= 2.0),
        "start_above_5": bool(s[0] >= 5.0),
        "onset_time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "peak_speed": float(np.nanmax(s)),
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "min_speed": float(np.nanmin(s)),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    years = {
        str(int(y)): {
            "n": int(len(g)),
            "share_start_above_2": float(g.start_above_2.mean()),
            "median_onset_time_to_5": float(g.onset_time_to_5.median()),
            "median_duration_s": float(g.duration_s.median()),
        }
        for y, g in events.groupby("draft_year")
    }
    report = {
        "n_events": int(len(events)),
        "median_duration_s": float(events.duration_s.median()),
        "median_peak_speed": float(events.peak_speed.median()),
        "median_onset_time_to_5": float(events.onset_time_to_5.median()),
        "share_late_peak": float(events.late_peak.mean()),
        "share_start_above_2": float(events.start_above_2.mean()),
        "share_start_above_5": float(events.start_above_5.mean()),
        "median_min_speed": float(events.min_speed.median()),
        "years": years,
        "note": "FOUR_BAG peak speed is a late finish. Some clips start already moving.",
    }
    with open(OUT / "four_bag_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
