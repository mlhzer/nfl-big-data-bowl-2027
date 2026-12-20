"""Holdout checks for DL PASS_RUSH_DRILL onset time-to-5.

Clock locked from traces: first crossing of 5 yd/s after onset at 1 yd/s.
Primary outcome is get-off. Pressure is a companion. Do not switch after years.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
EDGE = {"DE", "OLB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def increment(df, feat, y, controls):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < 15:
        return {"n": int(len(use))}

    def resid(col):
        return sm.OLS(use[col], sm.add_constant(use[controls], has_constant="add")).fit().resid

    rho, p = spearmanr(resid(feat), resid(y))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = pd.to_numeric(d.s, errors="coerce").to_numpy(float)
    x = pd.to_numeric(d.x, errors="coerce").to_numpy(float)
    y = pd.to_numeric(d.y, errors="coerce").to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    end = min(onset + 10, len(s) - 1)
    t5 = np.where(s[onset:] >= 5.0)[0]
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "t5": float(t5[0] * 0.1) if t5.size else np.nan,
        "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_type == "SKILL_DRILLS_DL")
        & (tracking.drill_name == "PASS_RUSH_DRILL")
    ]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    player = events.groupby("nfl_id")[["t5", "disp_1s"]].mean().reset_index()
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    board = outcomes.merge(player, on="nfl_id")
    board["draft_pick"] = num(board["draft_overall_pick"]).fillna(270)
    dl = board[(board.combine_position == "DL") & (board.rush_snaps.fillna(0) >= 40)].copy()
    controls = ["forty", "combine_weight", "combine_height", "draft_pick"]
    edge = dl[dl.nfl_position.isin(EDGE)]
    interior = dl[~dl.nfl_position.isin(EDGE)]
    loo = []
    for i in dl.index:
        rec = pair(dl.drop(i), "t5", "mean_get_off")
        if rec["rho"] is not None:
            loo.append(rec["rho"])
    report = {
        "n_dl40": int(len(dl)),
        "t5_get_off": pair(dl, "t5", "mean_get_off"),
        "t5_pressure": pair(dl, "t5", "pressure_rate_def"),
        "t5_forty": pair(dl, "t5", "forty"),
        "disp_get_off": pair(dl, "disp_1s", "mean_get_off"),
        "disp_pressure": pair(dl, "disp_1s", "pressure_rate_def"),
        "increment_t5_get_off": increment(dl, "t5", "mean_get_off", controls),
        "increment_t5_pressure": increment(dl, "t5", "pressure_rate_def", controls),
        "edge": {
            "n": int(len(edge)),
            "t5_get_off": pair(edge, "t5", "mean_get_off"),
            "t5_pressure": pair(edge, "t5", "pressure_rate_def"),
        },
        "interior": {
            "n": int(len(interior)),
            "t5_get_off": pair(interior, "t5", "mean_get_off"),
            "t5_pressure": pair(interior, "t5", "pressure_rate_def"),
        },
        "years": {
            str(int(y)): {
                "t5_get_off": pair(g, "t5", "mean_get_off", min_n=6),
                "t5_pressure": pair(g, "t5", "pressure_rate_def", min_n=6),
            }
            for y, g in dl.groupby("draft_year")
        },
        "loo_t5_get_off": {
            "rho_min": float(min(loo)) if loo else None,
            "rho_max": float(max(loo)) if loo else None,
            "all_positive": all(r > 0 for r in loo) if loo else None,
        },
        "note": "PASS_RUSH_DRILL onset time-to-5 is a locked rush clock. Freeze only after year, detector, leave-one-player, position, and football-sense survival.",
    }
    with open(OUT / "pass_rush_holdout_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
