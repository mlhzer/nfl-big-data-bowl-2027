"""Diagnose the weaker 2024 forty tracking reconstruction."""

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


def forty_event(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    step = np.hypot(np.diff(x[onset:], prepend=x[onset]), np.diff(y[onset:], prepend=y[onset]))
    step[0] = 0
    dist = np.cumsum(step)
    t = np.nan
    for i in range(1, len(dist)):
        if dist[i] >= 40.0:
            prev = dist[i - 1]
            frac = 0.0 if dist[i] == prev else (40.0 - prev) / (dist[i] - prev)
            t = (i - 1 + frac) * 0.1
            break
    # Slow launch: speed stays below 3 yd/s for more than 0.6 s after onset.
    slow = bool(onset + 6 < len(s) and np.nanmax(s[onset : onset + 7]) < 3.0)
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "draft_year": int(d.draft_year.iloc[0]),
        "track_forty": t,
        "path_yd": float(dist[-1]) if len(dist) else np.nan,
        "reached": bool(np.isfinite(t)),
        "slow_launch": slow,
        "onset_s": onset * 0.1,
        "peak": float(np.nanmax(s)),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == "FORTY_YARD_DASH")]
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    events = pd.DataFrame([forty_event(g) for _, g in tracking.groupby("event_id")])
    player = events.groupby("nfl_id").agg(
        track_forty=("track_forty", "mean"),
        draft_year=("draft_year", "first"),
        slow_launch=("slow_launch", "max"),
        n_reached=("reached", "sum"),
        n_events=("reached", "size"),
    ).reset_index()
    board = player.merge(combine[["nfl_id", "forty"]], on="nfl_id").dropna(subset=["track_forty", "forty"])
    board["err"] = board.track_forty - board.forty
    board["abs_err"] = board.err.abs()

    years = {}
    for year, g in board.groupby("draft_year"):
        ev = events[events.draft_year == year]
        rho, p = spearmanr(g.track_forty, g.forty)
        years[str(int(year))] = {
            "n": int(len(g)),
            "rho": float(rho),
            "p": float(p),
            "median_abs_err": float(g.abs_err.median()),
            "median_bias": float(g.err.median()),
            "n_abs_err_gt_0_5": int((g.abs_err > 0.5).sum()),
            "share_events_short": float((~ev.reached).mean()),
            "share_slow_launch_events": float(ev.slow_launch.mean()),
            "median_onset_s": float(ev.onset_s.median()),
        }

    slow = board[board.slow_launch]
    clean = board[~board.slow_launch]
    report = {
        "years": years,
        "slow_launch_players": {
            "n": int(len(slow)),
            "median_abs_err": float(slow.abs_err.median()) if len(slow) else None,
        },
        "no_slow_launch": {
            "n": int(len(clean)),
            "rho": float(spearmanr(clean.track_forty, clean.forty)[0]) if len(clean) >= 8 else None,
            "median_abs_err": float(clean.abs_err.median()) if len(clean) else None,
            "years": {
                str(int(year)): {
                    "n": int(len(g)),
                    "rho": float(spearmanr(g.track_forty, g.forty)[0]) if len(g) >= 8 else None,
                    "median_abs_err": float(g.abs_err.median()),
                }
                for year, g in clean.groupby("draft_year")
            },
        },
    }
    with open(OUT / "forty_2024_diagnosis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
