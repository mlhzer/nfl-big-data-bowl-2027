"""Football-sense audit of OL_PULL_DRILL_LONG_PULL_RIGHT.

Locked from traces: peak speed is a late finish. Time-to-5 is a finish clock if
the median is after 3 s and every clip peaks in the last 2 s. A mid-clip speed
minimum before time-to-5 marks the pull turn.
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
DRILL = "OL_PULL_DRILL_LONG_PULL_RIGHT"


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
    # Pull turn: after speed has reached 2.5 yd/s, the slowest frame before time-to-5.
    turn = None
    if t5i is not None and t5i >= 3:
        reached = np.where(post[:t5i] >= 2.5)[0]
        if reached.size:
            start = int(reached[0])
            if t5i > start:
                turn = int(start + np.nanargmin(post[start : t5i + 1]))
    return {
        "duration_s": float((len(s) - 1) * 0.1),
        "time_to_5": float(t5i * 0.1) if t5i is not None else np.nan,
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "turn_before_t5": bool(turn is not None and turn < t5i),
        "turn_s": float(turn * 0.1) if turn is not None else np.nan,
        "min_speed_before_t5": float(post[turn]) if turn is not None else np.nan,
        "t5_after_3s": bool(t5i is not None and t5i * 0.1 >= 3.0),
        "found_turn": bool(turn is not None),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    report = {
        "n_events": int(len(events)),
        "median_duration_s": float(events.duration_s.median()),
        "median_time_to_5": float(events.time_to_5.median()),
        "share_late_peak": float(events.late_peak.mean()),
        "share_t5_after_3s": float(events.t5_after_3s.mean()),
        "share_found_turn": float(events.found_turn.mean()),
        "share_turn_before_t5": float(events.turn_before_t5.mean()),
        "median_turn_s": float(events.turn_s.median()),
        "median_min_speed_before_t5": float(events.min_speed_before_t5.median()),
        "median_t5_minus_turn": float((events.time_to_5 - events.turn_s).median()),
        "note": "Long-pull time-to-5 is a finish clock after the pull turn, not the pull itself.",
    }
    with open(OUT / "long_pull_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
