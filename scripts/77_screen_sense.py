"""Football-sense audit of SCREEN_DRILL.

Locked from traces: clips start near rest, then accelerate. A mid-sprint reset
is a drop below 1 yd/s after speed first reaches 2 yd/s and before 5 yd/s.
Onset delay is the first frame at or above 1 yd/s.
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


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s >= 5.0)[0]
    t5i = int(t5[0]) if t5.size else None
    first2 = np.where(s >= 2.0)[0]
    reset = False
    if first2.size and t5i is not None and t5i > int(first2[0]):
        reset = bool(np.any(s[int(first2[0]) : t5i] < 1.0))
    return {
        "draft_year": int(d.draft_year.iloc[0]),
        "onset_s": float(onset * 0.1),
        "onset_time_to_5": float((t5i - onset) * 0.1) if t5i is not None else np.nan,
        "clip_time_to_5": float(t5i * 0.1) if t5i is not None else np.nan,
        "reset_before_5": reset,
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "start_speed": float(s[0]),
        "duration_s": float((len(s) - 1) * 0.1),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == "SCREEN_DRILL")]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    years = {}
    for year, g in events.groupby("draft_year"):
        years[str(int(year))] = {
            "n": int(len(g)),
            "median_onset_s": float(g.onset_s.median()),
            "median_onset_time_to_5": float(g.onset_time_to_5.median()),
            "median_clip_time_to_5": float(g.clip_time_to_5.median()),
            "share_reset_before_5": float(g.reset_before_5.mean()),
            "median_start_speed": float(g.start_speed.median()),
            "median_duration_s": float(g.duration_s.median()),
        }
    report = {
        "n_events": int(len(events)),
        "share_late_peak": float(events.late_peak.mean()),
        "share_reset_before_5": float(events.reset_before_5.mean()),
        "years": years,
        "note": "SCREEN clips start near rest. A reset is a drop below 1 yd/s after first reaching 2 yd/s and before 5 yd/s.",
    }
    with open(OUT / "screen_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
