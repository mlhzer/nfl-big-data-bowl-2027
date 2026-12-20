"""Football-sense audit of WR SLOT_STRIKE_ROUTE_LEFT.

Locked from traces: after speed first reaches 2.5 yd/s, the plant is the
slowest frame in the next 2.0 s. Time-to-5 is compared with that plant.
Year medians are structure only.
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
DRILL = "SLOT_STRIKE_ROUTE_LEFT"


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = pd.to_numeric(d.s, errors="coerce").to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    t5_i = onset + int(t5[0]) if t5.size else None
    first25 = np.where(s >= 2.5)[0]
    plant_i = None
    plant_s = np.nan
    if first25.size:
        start = int(first25[0])
        stop = min(len(s), start + 21)
        plant_i = start + int(np.nanargmin(s[start:stop]))
        plant_s = float(s[plant_i])
    return {
        "draft_year": int(d.draft_year.iloc[0]),
        "duration_s": float((len(s) - 1) * 0.1),
        "onset_time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "clip_time_to_5": float(t5_i * 0.1) if t5_i is not None else np.nan,
        "plant_s": float(plant_i * 0.1) if plant_i is not None else np.nan,
        "plant_speed": plant_s,
        "t5_before_plant": bool(t5_i is not None and plant_i is not None and t5_i < plant_i),
        "t5_after_plant": bool(t5_i is not None and plant_i is not None and t5_i > plant_i),
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_type == "SKILL_DRILLS_WR")
        & (tracking.drill_name == DRILL)
    ]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    years = {
        str(int(year)): {
            "n": int(len(g)),
            "median_onset_time_to_5": float(g.onset_time_to_5.median()),
            "median_clip_time_to_5": float(g.clip_time_to_5.median()),
            "median_plant_s": float(g.plant_s.median()),
            "median_plant_speed": float(g.plant_speed.median()),
            "share_t5_before_plant": float(g.t5_before_plant.mean()),
            "share_t5_after_plant": float(g.t5_after_plant.mean()),
        }
        for year, g in events.groupby("draft_year")
    }
    report = {
        "n_events": int(len(events)),
        "median_onset_time_to_5": float(events.onset_time_to_5.median()),
        "median_plant_s": float(events.plant_s.median()),
        "median_plant_speed": float(events.plant_speed.median()),
        "share_t5_before_plant": float(events.t5_before_plant.mean()),
        "share_t5_after_plant": float(events.t5_after_plant.mean()),
        "share_late_peak": float(events.late_peak.mean()),
        "years": years,
        "note": "SLOT_STRIKE plant is the slowest frame in the 2.0 s after speed first reaches 2.5 yd/s.",
    }
    with open(OUT / "slot_strike_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
