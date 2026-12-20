"""Does Sunday first-second displacement rank pressure beyond get-off and forty?"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
EDGE = {"DE", "OLB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual(df, feat, y, controls):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < 15:
        return {"n": int(len(use))}
    rx = sm.OLS(use[feat], sm.add_constant(use[controls], has_constant="add")).fit().resid
    ry = sm.OLS(use[y], sm.add_constant(use[controls], has_constant="add")).fit().resid
    rho, p = spearmanr(rx, ry)
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    rush = plays[
        (plays.season_type == "REG")
        & plays.player_get_off.notna()
        & plays.lined_up_position.astype(str).isin(DL_POS)
    ]
    sunday = (
        kin.merge(rush[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
        .groupby("nfl_id")
        .disp_1s.mean()
        .rename("sunday_disp")
        .reset_index()
    )
    dl = outcomes[(outcomes.combine_position == "DL") & (outcomes.rush_snaps.fillna(0) >= 40)].merge(sunday, on="nfl_id")
    edge = dl[dl.nfl_position.isin(EDGE)]
    report = {
        "dl_disp_pressure": pair(dl, "sunday_disp", "pressure_rate_def"),
        "dl_get_off_pressure": pair(dl, "mean_get_off", "pressure_rate_def"),
        "dl_disp_pressure_after_get_off": residual(dl, "sunday_disp", "pressure_rate_def", ["mean_get_off"]),
        "dl_disp_pressure_after_forty_get_off": residual(dl, "sunday_disp", "pressure_rate_def", ["forty", "mean_get_off"]),
        "edge_disp_pressure_after_get_off": residual(edge, "sunday_disp", "pressure_rate_def", ["mean_get_off"]),
        "edge_2025_disp_pressure": pair(edge[edge.draft_year == 2025], "sunday_disp", "pressure_rate_def", min_n=6),
        "note": "Get-off is itself a first-movement clock, so Sunday displacement vs get-off is a measurement check. Pressure is the less tautological outcome.",
    }
    with open(OUT / "sunday_pressure_increment_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
