"""Holdouts for locked red-zone fade time-to-5.

Structure: the fade is a continuous diagonal stem. A 25-degree heading-change
break appears on only 35% of clips. Time-to-5 is stem acceleration.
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
DRILL = "RED_ZONE_FADE_RIGHT"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual(df, feat, y, controls, min_n=15):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < min_n:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def t5(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    hit5 = np.where(s[onset:] >= 5.0)[0]
    return float(hit5[0] * 0.1) if hit5.size else np.nan


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_name.eq(DRILL)].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    rows = [{"nfl_id": int(g.nfl_id.iloc[0]), "t5": t5(g)} for _, g in tracking.groupby("event_id")]
    feat = pd.DataFrame(rows).groupby("nfl_id").t5.mean().reset_index()
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    base = left.merge(outcomes.drop(columns=[c for c in outcomes.columns if c in left.columns and c != "nfl_id"]), on="nfl_id")
    base["draft_pick"] = num(base["draft_overall_pick"]).fillna(270)
    wr = base[(base.combine_position == "WR") & (base.targets.fillna(0) >= 20)].merge(feat, on="nfl_id", how="left")
    report = {
        "board_n": int(wr.t5.notna().sum()),
        "t5_sep": pair(wr, "t5", "mean_sep"),
        "t5_catch": pair(wr, "t5", "catch_rate"),
        "t5_forty": pair(wr, "t5", "forty"),
        "residual_sep": residual(wr, "t5", "mean_sep", ["forty", "combine_weight", "combine_height", "draft_pick"]),
        "years_sep": {str(int(y)): pair(g, "t5", "mean_sep", min_n=6) for y, g in wr.groupby("draft_year")},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
