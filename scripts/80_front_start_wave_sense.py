"""Football-sense audit of FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION.

Locked from traces: clips start near rest, then run a multi-plant wave, and
peak speed is a late finish. Time-to-5 is the first crossing of 5 yd/s after
onset at 1 yd/s. A year clock shift is reported as structure, not a recut.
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
DRILL = "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION"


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
    # plant: local speed minimum below 1.5 yd/s after first reaching 2.5 yd/s
    first25 = np.where(s >= 2.5)[0]
    plants = 0
    first_plant = np.nan
    if first25.size:
        i = int(first25[0]) + 1
        while i < len(s) - 1:
            if s[i] <= s[i - 1] and s[i] <= s[i + 1] and s[i] < 1.5:
                plants += 1
                if not np.isfinite(first_plant):
                    first_plant = i * 0.1
                i += 3
            else:
                i += 1
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "draft_year": int(d.draft_year.iloc[0]),
        "duration_s": float((len(s) - 1) * 0.1),
        "start_speed": float(s[0]),
        "onset_s": float(onset * 0.1),
        "onset_time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "clip_time_to_5": float(t5_i * 0.1) if t5_i is not None else np.nan,
        "t5_in_last_2s": bool(t5_i is not None and t5_i * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "n_plants": plants,
        "first_plant_s": first_plant,
        "t5_before_first_plant": bool(t5_i is not None and np.isfinite(first_plant) and t5_i * 0.1 < first_plant),
        "hit5_first_4s": bool(np.any(s[: min(41, len(s))] >= 5.0)),
        "peak_first_4s": float(np.nanmax(s[: min(41, len(s))])),
        "duration_lt_10": bool(((len(s) - 1) * 0.1) < 10.0),
        "x_range": float(np.nanmax(x) - np.nanmin(x)),
        "y_range": float(np.nanmax(y) - np.nanmin(y)),
        "peak_speed": float(np.nanmax(s)),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_type == "SKILL_DRILLS_DL")
        & (tracking.drill_name == DRILL)
    ]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    years = {
        str(int(year)): {
            "n": int(len(g)),
            "median_duration_s": float(g.duration_s.median()),
            "median_onset_time_to_5": float(g.onset_time_to_5.median()),
            "median_clip_time_to_5": float(g.clip_time_to_5.median()),
            "share_t5_in_last_2s": float(g.t5_in_last_2s.mean()),
            "median_n_plants": float(g.n_plants.median()),
            "median_first_plant_s": float(g.first_plant_s.median()),
            "share_t5_before_first_plant": float(g.t5_before_first_plant.mean()),
            "share_hit5_first_4s": float(g.hit5_first_4s.mean()),
            "median_peak_first_4s": float(g.peak_first_4s.median()),
            "share_duration_lt_10": float(g.duration_lt_10.mean()),
        }
        for year, g in events.groupby("draft_year")
    }
    report = {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "median_duration_s": float(events.duration_s.median()),
        "median_start_speed": float(events.start_speed.median()),
        "median_onset_s": float(events.onset_s.median()),
        "median_onset_time_to_5": float(events.onset_time_to_5.median()),
        "median_clip_time_to_5": float(events.clip_time_to_5.median()),
        "share_late_peak": float(events.late_peak.mean()),
        "share_t5_in_last_2s": float(events.t5_in_last_2s.mean()),
        "median_n_plants": float(events.n_plants.median()),
        "median_first_plant_s": float(events.first_plant_s.median()),
        "share_t5_before_first_plant": float(events.t5_before_first_plant.mean()),
        "share_hit5_first_4s": float(events.hit5_first_4s.mean()),
        "median_peak_first_4s": float(events.peak_first_4s.median()),
        "share_duration_lt_10": float(events.duration_lt_10.mean()),
        "median_x_range": float(events.x_range.median()),
        "median_y_range": float(events.y_range.median()),
        "median_peak_speed": float(events.peak_speed.median()),
        "years": years,
        "note": "FRONT_START_WAVE is a multi-plant wave with a late finish. Time-to-5 is reported by year as structure only.",
    }
    with open(OUT / "front_start_wave_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
