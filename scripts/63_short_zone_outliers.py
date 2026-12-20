"""Named-player and outlier audit for the unfrozen DL short-zone clock."""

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


def gather_disp(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    gather = np.where(s < 1.0)[0]
    g0 = int(gather[0]) if gather.size else 0
    hit = np.where(s[g0:] >= 1.0)[0]
    onset = g0 + int(hit[0]) if hit.size else g0
    end = min(onset + 10, len(s) - 1)
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "disp_gather": float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan,
        "start_speed": float(s[0]),
        "duration_s": (len(s) - 1) * 0.1,
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_name == "SHORT_ZONE_BREAKS")
        & (tracking.drill_type == "SKILL_DRILLS_DL")
    ]
    events = pd.DataFrame([gather_disp(g) for _, g in tracking.groupby("event_id")])
    player = events.groupby("nfl_id")[["disp_gather", "start_speed", "duration_s"]].mean().reset_index()
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    board = outcomes.merge(player, on="nfl_id")
    board = board[(board.combine_position == "DL") & (board.rush_snaps.fillna(0) >= 40)].copy()
    board["disp_z"] = (board.disp_gather - board.disp_gather.mean()) / board.disp_gather.std(ddof=0)
    hi = board.sort_values("disp_gather", ascending=False)
    lo = board.sort_values("disp_gather", ascending=True)
    # Drop the two most extreme displacement players as a sensitivity check, not a freeze rule.
    trimmed = board[(board.disp_z.abs() <= 2.0)]
    report = {
        "n": int(len(board)),
        "disp_iqr": float(board.disp_gather.quantile(0.75) - board.disp_gather.quantile(0.25)),
        "n_abs_z_gt_2": int((board.disp_z.abs() > 2.0).sum()),
        "high_disp": hi[["display_name", "draft_year", "nfl_position", "disp_gather", "mean_get_off", "pressure_rate_def", "start_speed"]].head(5).to_dict(orient="records"),
        "low_disp": lo[["display_name", "draft_year", "nfl_position", "disp_gather", "mean_get_off", "pressure_rate_def", "start_speed"]].head(5).to_dict(orient="records"),
        "pressure_without_abs_z_gt_2": pair(trimmed, "disp_gather", "pressure_rate_def"),
        "get_off_without_abs_z_gt_2": pair(trimmed, "disp_gather", "mean_get_off"),
        "start_speed_vs_disp": pair(board, "start_speed", "disp_gather"),
    }
    with open(OUT / "short_zone_outlier_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
