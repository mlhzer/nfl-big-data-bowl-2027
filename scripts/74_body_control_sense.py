"""Football-sense audit of DL BODY_CONTROL_DRILL.

Locked from traces: peak speed is a late finish. First-second displacement is
the early body-control movement before that finish. Time-to-5 is not a first
step if the median clock is after 3 s.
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
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    end = min(onset + 10, len(s) - 1)
    t5 = np.where(s[onset:] >= 5.0)[0]
    post = s[onset : end + 1]
    dropped = bool(len(post) > 1 and np.any(post[1:] < 1.0))
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "duration_s": float((len(s) - 1) * 0.1),
        "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])),
        "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "x_range": float(np.nanmax(x) - np.nanmin(x)),
        "y_range": float(np.nanmax(y) - np.nanmin(y)),
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "dropped_in_first_second": dropped,
        "first_second_peak": float(np.nanmax(post)) if len(post) else np.nan,
        "t5_before_2s": bool(t5.size and t5[0] * 0.1 < 2.0),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == "BODY_CONTROL_DRILL")]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    report = {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "median_duration_s": float(events.duration_s.median()),
        "median_disp_1s": float(events.disp_1s.median()),
        "median_time_to_5": float(events.time_to_5.median()),
        "median_x_range": float(events.x_range.median()),
        "median_y_range": float(events.y_range.median()),
        "share_late_peak": float(events.late_peak.mean()),
        "share_t5_before_2s": float(events.t5_before_2s.mean()),
        "share_dropped_in_first_second": float(events.dropped_in_first_second.mean()),
        "median_first_second_peak": float(events.first_second_peak.median()),
        "note": "BODY_CONTROL first-second displacement is early movement before a late finish sprint.",
    }
    with open(OUT / "body_control_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
