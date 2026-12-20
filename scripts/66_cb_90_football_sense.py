"""Football-sense audit of the unfrozen CB 90-degree clock.

Locked structure question: is time-to-5 mostly a delayed break after the pedal,
or just a faster finish? Heading is noisy on the backpedal, so the break is the
first frame after onset where |y| has moved 1.0 yard from the median y of the
first 1.5 s after onset. Onset is the first frame at or above 1 yd/s, the same
origin as the locked time-to-5 clock. Clip-start break times mix setup delay
with the pedal and are not used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DRILL = "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    if not np.isfinite(rho):
        return {"n": int(len(d)), "rho": None, "p": None}
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    y = d.y.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    post_s = s[onset:]
    post_y = y[onset:]
    t5 = np.where(post_s >= 5.0)[0]
    stem_y = float(np.nanmedian(post_y[: min(len(post_y), 16)]))
    br = np.where(np.abs(post_y - stem_y) >= 1.0)[0]
    trans = int(br[0]) if br.size else np.nan
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "onset_s": float(onset * 0.1),
        "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "break_s": float(trans * 0.1) if np.isfinite(trans) else np.nan,
        "break_to_5": float((t5[0] - trans) * 0.1) if t5.size and np.isfinite(trans) else np.nan,
        "speed_2s": float(post_s[min(20, len(post_s) - 1)]),
        "t5_after_break": bool(t5.size and np.isfinite(trans) and int(t5[0]) >= trans),
        "found": bool(br.size),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    player = events.groupby("nfl_id")[["time_to_5", "break_s", "break_to_5", "speed_2s", "onset_s"]].mean().reset_index()
    share_after = float(events.t5_after_break.mean())
    cb = pd.read_csv(OUT / "cb_transition_players.csv").merge(player, on="nfl_id", how="left")
    board = cb.dropna(subset=["time_to_5", "coverage_epa"])
    report = {
        "n": int(len(board)),
        "n_events": int(len(events)),
        "found_share": float(events.found.mean()),
        "share_events_t5_after_break": share_after,
        "median_onset_s": float(events.onset_s.median()),
        "late_onset_share": float((events.onset_s > 1.0).mean()),
        "median_time_to_5": float(board.time_to_5.median()),
        "median_break_s": float(board.break_s.median()),
        "median_break_to_5": float(board.break_to_5.median()),
        "t5_vs_break": pair(board, "time_to_5", "break_s"),
        "t5_vs_break_to_5": pair(board, "time_to_5", "break_to_5"),
        "t5_vs_speed_2s": pair(board, "time_to_5", "speed_2s"),
        "break_epa": pair(board, "break_s", "coverage_epa"),
        "break_to_5_epa": pair(board, "break_to_5", "coverage_epa"),
        "speed_2s_epa": pair(board, "speed_2s", "coverage_epa"),
        "years_break_epa": {str(int(y)): pair(g, "break_s", "coverage_epa", min_n=6) for y, g in board.groupby("draft_year")},
        "years_break_to_5_epa": {str(int(y)): pair(g, "break_to_5", "coverage_epa", min_n=6) for y, g in board.groupby("draft_year")},
        "note": "Break time is onset-aligned. Clip-start break times mix setup delay with the pedal.",
    }
    with open(OUT / "cb_90_football_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
