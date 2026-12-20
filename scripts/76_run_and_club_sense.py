"""Football-sense audit of RUN_AND_CLUB_DRILL.

Locked from traces: time-to-5 is a late clock if the median is after 5 s.
A club/turn is the slowest frame after speed has first reached 3 yd/s and
before time-to-5.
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
DRILL = "RUN_AND_CLUB_DRILL"


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    post = s[onset:]
    t5 = np.where(post >= 5.0)[0]
    t5i = int(t5[0]) if t5.size else None
    turn = None
    if t5i is not None and t5i >= 3:
        reached = np.where(post[:t5i] >= 3.0)[0]
        if reached.size:
            start = int(reached[0])
            if t5i > start:
                turn = int(start + np.nanargmin(post[start : t5i + 1]))
    return {
        "reached_5": bool(t5.size),
        "time_to_5": float(t5i * 0.1) if t5i is not None else np.nan,
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "turn_before_t5": bool(turn is not None and t5i is not None and turn < t5i),
        "turn_s": float(turn * 0.1) if turn is not None else np.nan,
        "min_speed_at_turn": float(post[turn]) if turn is not None else np.nan,
        "peak_speed": float(np.nanmax(s)),
        "duration_s": float((len(s) - 1) * 0.1),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    reached = events[events.reached_5]
    report = {
        "n_events": int(len(events)),
        "share_reached_5": float(events.reached_5.mean()),
        "median_duration_s": float(events.duration_s.median()),
        "median_peak_speed": float(events.peak_speed.median()),
        "median_time_to_5": float(reached.time_to_5.median()) if len(reached) else None,
        "share_late_peak": float(events.late_peak.mean()),
        "share_turn_before_t5": float(reached.turn_before_t5.mean()) if len(reached) else None,
        "median_turn_s": float(reached.turn_s.median()) if len(reached) else None,
        "median_min_speed_at_turn": float(reached.min_speed_at_turn.median()) if len(reached) else None,
        "median_t5_minus_turn": float((reached.time_to_5 - reached.turn_s).median()) if len(reached) else None,
        "note": "RUN_AND_CLUB time-to-5 is a late recovery clock after the club turn.",
    }
    with open(OUT / "run_and_club_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
