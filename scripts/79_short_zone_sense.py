"""Football-sense audit of DL SHORT_ZONE_BREAKS.

Locked from traces before any new outcome link:
- Clips start near rest. Onset is the first frame at or above 1 yd/s.
- First-second displacement is the opening drop: y falls in that window, and the
  deepest y always arrives later.
- A return is a climb of at least 3 yd after the deepest y. A one-way clip ends
  at least 3 yd below the start and does not climb 3 yd after the deepest y.
- 2025 INSIDE, FORWARD, and FLAT_WHEEL are reported as structure checks. The
  locked 2025 analogue stays INSIDE. Do not switch after seeing outcomes.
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
    s = pd.to_numeric(d.s, errors="coerce").to_numpy(float)
    x = pd.to_numeric(d.x, errors="coerce").to_numpy(float)
    y = pd.to_numeric(d.y, errors="coerce").to_numpy(float)
    y0 = float(y[0])
    drop = np.where(y <= y0 - 1.0)[0]
    drop_i = int(drop[0]) if drop.size else None
    ymin_i = int(np.nanargmin(y))
    recover_yd = float(np.nanmax(y[ymin_i:]) - y[ymin_i]) if ymin_i < len(y) - 1 else 0.0
    drop_then_return = bool(drop_i is not None and recover_yd >= 3.0 and ymin_i < len(y) - 5)
    one_way = bool(y[-1] <= y0 - 3.0 and recover_yd < 3.0)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    end = min(onset + 10, len(s) - 1)
    t5 = np.where(s[onset:] >= 5.0)[0]
    first2 = np.where(s >= 2.0)[0]
    reset = bool(first2.size and np.any(s[int(first2[0]) :] < 1.0))
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "draft_year": int(d.draft_year.iloc[0]),
        "duration_s": float((len(s) - 1) * 0.1),
        "start_speed": float(s[0]),
        "start_below_1": bool(s[0] < 1.0),
        "onset_s": float(onset * 0.1),
        "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])),
        "y_fall_1s": float(y[onset] - y[end]),
        "onset_time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "ymin_t": float(ymin_i * 0.1),
        "ymin_after_1s": bool(ymin_i > end),
        "y_falling_in_1s": bool((y[onset] - y[end]) >= 1.0),
        "recover_yd": recover_yd,
        "drop_then_return": drop_then_return,
        "one_way": one_way,
        "net_dy": float(y[-1] - y0),
        "reset_after_2": reset,
        "late_peak": bool(np.nanargmax(s) * 0.1 >= ((len(s) - 1) * 0.1) - 2.0),
        "x_range": float(np.nanmax(x) - np.nanmin(x)),
        "y_range": float(np.nanmax(y) - np.nanmin(y)),
    }


def summarize(events: pd.DataFrame) -> dict:
    player_return = events.groupby("nfl_id").drop_then_return.mean()
    years = {
        str(int(year)): {
            "n": int(len(g)),
            "share_return": float(g.drop_then_return.mean()),
            "share_one_way": float(g.one_way.mean()),
            "median_onset_time_to_5": float(g.onset_time_to_5.median()),
            "median_disp_1s": float(g.disp_1s.median()),
            "median_ymin_t": float(g.ymin_t.median()),
            "median_net_dy": float(g.net_dy.median()),
        }
        for year, g in events.groupby("draft_year")
    }
    return {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "median_duration_s": float(events.duration_s.median()),
        "median_start_speed": float(events.start_speed.median()),
        "share_start_below_1": float(events.start_below_1.mean()),
        "n_start_above_2": int((events.start_speed > 2.0).sum()),
        "median_onset_s": float(events.onset_s.median()),
        "median_disp_1s": float(events.disp_1s.median()),
        "median_y_fall_1s": float(events.y_fall_1s.median()),
        "share_y_falling_in_1s": float(events.y_falling_in_1s.mean()),
        "share_ymin_after_1s": float(events.ymin_after_1s.mean()),
        "median_onset_time_to_5": float(events.onset_time_to_5.median()),
        "median_ymin_t": float(events.ymin_t.median()),
        "share_return": float(events.drop_then_return.mean()),
        "share_one_way": float(events.one_way.mean()),
        "median_net_dy": float(events.net_dy.median()),
        "share_reset_after_2": float(events.reset_after_2.mean()),
        "share_late_peak": float(events.late_peak.mean()),
        "median_x_range": float(events.x_range.median()),
        "median_y_range": float(events.y_range.median()),
        "players_all_return": int((player_return == 1).sum()),
        "players_no_return": int((player_return == 0).sum()),
        "players_mixed_attempts": int(((player_return > 0) & (player_return < 1)).sum()),
        "years": years,
    }


def load_events(tracking: pd.DataFrame, drill: str) -> pd.DataFrame:
    sub = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_type == "SKILL_DRILLS_DL")
        & (tracking.drill_name == drill)
    ]
    return pd.DataFrame([clocks(g) for _, g in sub.groupby("event_id")])


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    primary = load_events(tracking, "SHORT_ZONE_BREAKS")
    report = summarize(primary)
    report["analogues_2025"] = {
        drill: summarize(load_events(tracking, drill))
        for drill in [
            "SHORT_ZONE_BREAK_INSIDE",
            "SHORT_ZONE_BREAK_FORWARD",
            "SHORT_ZONE_BREAK_FLAT_WHEEL",
        ]
    }
    report["note"] = (
        "SHORT_ZONE_BREAKS first-second displacement is the opening drop from rest. "
        "2023-2024 traces mix one-way and return paths. 2025 INSIDE always returns. "
        "2025 FORWARD is one-way. Do not switch the locked analogue after outcomes."
    )
    with open(OUT / "short_zone_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
