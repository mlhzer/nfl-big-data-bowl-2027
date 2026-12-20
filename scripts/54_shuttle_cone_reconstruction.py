"""Shuttle and three-cone tracking reconstruction versus official times.

Locked before looking at outcome ranks:
- Short shuttle is a 20-yard drill. Reconstruction requires the onset-aligned
  path to reach 20 yards.
- Three-cone reconstruction uses onset-aligned clip time and time to 20 yards of
  path, because the recorded traces typically cover about 23 yards.
These are measurement checks, not ranking claims.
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


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def year_links(board, feat, y, min_n=12):
    return {str(int(year)): pair(g, feat, y, min_n=min_n) for year, g in board.groupby("draft_year")}


def event_clocks(g: pd.DataFrame) -> dict:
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

    def time_to(target):
        for i in range(1, len(dist)):
            if dist[i] >= target:
                prev = dist[i - 1]
                frac = 0.0 if dist[i] == prev else (target - prev) / (dist[i] - prev)
                return float((i - 1 + frac) * 0.1)
        return np.nan

    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "draft_year": int(d.draft_year.iloc[0]),
        "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
        "path_yd": float(dist[-1]) if len(dist) else np.nan,
        "clip_s": float((len(s) - 1 - onset) * 0.1),
        "t15": time_to(15.0),
        "t20": time_to(20.0),
        "t22": time_to(22.0),
        "broken": bool(len(dist) and dist[-1] < 10.0),
        "xspan": float(x.max() - x.min()) if len(x) else np.nan,
    }


def drill_report(tracking, combine, drill, official_col, path_need):
    events = pd.DataFrame(
        [event_clocks(g) for _, g in tracking[tracking.drill_name == drill].groupby("event_id")]
    )
    player = events.groupby("nfl_id")[["path_yd", "clip_s", "t15", "t20", "t22"]].mean().reset_index()
    board = combine[["nfl_id", official_col, "draft_year"]].merge(player, on="nfl_id", how="inner")
    rel = []
    for _, g in events.sort_values("attempt").groupby("nfl_id"):
        if len(g) >= 2 and g.t20.notna().sum() >= 2:
            rel.append({"a": float(g.t20.iloc[0]), "b": float(g.t20.iloc[1])})
    return {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "median_path_yd": float(events.path_yd.median()),
        "n_events_reaching_needed_path": int((events.path_yd >= path_need).sum()),
        "n_broken_events": int(events.broken.sum()),
        "median_xspan_yd": float(events.xspan.median()),
        "n_events_xspan_ge_9": int((events.xspan >= 9.0).sum()),
        "clip_vs_official": pair(board, "clip_s", official_col, min_n=20),
        "t20_vs_official": pair(board, "t20", official_col, min_n=20),
        "t22_vs_official": pair(board, "t22", official_col, min_n=20),
        "t20_attempt_reliability": pair(pd.DataFrame(rel), "a", "b") if rel else {"n": 0, "rho": None, "p": None},
        "years_t20": year_links(board, "t20", official_col),
        "years_clip": year_links(board, "clip_s", official_col),
        "median_abs_err_t20": float((board.t20 - board[official_col]).abs().median())
        if board.t20.notna().any()
        else None,
        "median_bias_t20": float((board.t20 - board[official_col]).median()) if board.t20.notna().any() else None,
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"]
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    report = {
        "short_shuttle": drill_report(tracking, combine, "SHORT_SHUTTLE", "short_shuttle", 20.0),
        "three_cone": drill_report(tracking, combine, "THREE_CONE_DRILL", "three_cone", 20.0),
        "shuttle_note": "Official shuttle is 20 yards. Tracking reconstruction is withheld unless the path reaches 20 yards.",
    }
    with open(OUT / "shuttle_cone_reconstruction_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
