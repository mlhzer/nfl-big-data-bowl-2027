"""Follow-up holdouts for Sunday DL run-snap tackle-for-loss.

Get-off stays the primary Sunday DL board. TFL is a companion run-defense
check and is not swapped in after seeing these rates.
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
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
EDGE = {"DE", "OLB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"])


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


def leave_one(df, a, b) -> dict:
    d = df[[a, b, "nfl_id"]].dropna()
    rhos = []
    for nfl_id in d.nfl_id:
        sub = d[d.nfl_id != nfl_id]
        rho, _ = spearmanr(sub[a], sub[b])
        rhos.append(float(rho))
    return {"n": int(len(d)), "min": min(rhos), "max": max(rhos)} if rhos else {"n": 0}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    dl = reg[reg.lined_up_position.astype(str).isin(DL_POS) & reg.pass_result.isna()].copy()
    dl["tackle_for_loss"] = as_bool(dl.tackle_for_loss).astype(float)
    keys = dl[["game_id", "play_id", "nfl_id", "season", "team_abbr", "tackle_for_loss"]].drop_duplicates()
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        tfl_rate=("tackle_for_loss", "mean"),
    )
    team = merged.groupby(["season", "team_abbr"]).tackle_for_loss.mean().rename("team_tfl").reset_index()
    player_team = (
        merged.groupby(["nfl_id", "season", "team_abbr"]).tackle_for_loss.mean().rename("player_tfl").reset_index()
        .merge(team, on=["season", "team_abbr"])
    )
    player_team["adj_tfl"] = player_team.player_tfl - player_team.team_tfl
    adj = player_team.groupby("nfl_id").adj_tfl.mean().reset_index()
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    left["draft_pick"] = num(left.draft_overall_pick).fillna(270)
    dl40 = left.merge(board, on="nfl_id").merge(adj, on="nfl_id", how="left")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.run_snaps >= 40)].copy()
    edge = dl40[dl40.nfl_position.isin(EDGE)]
    report = {
        "n": int(len(dl40)),
        "tfl_iqr": float(dl40.tfl_rate.quantile(0.75) - dl40.tfl_rate.quantile(0.25)),
        "tfl_median": float(dl40.tfl_rate.median()),
        "residual_forty_size_draft": residual(
            dl40, "sunday_disp", "tfl_rate", ["forty", "combine_weight", "combine_height", "draft_pick"]
        ),
        "team_adjusted": pair(dl40, "sunday_disp", "adj_tfl"),
        "leave_one": leave_one(dl40, "sunday_disp", "tfl_rate"),
        "edge_years": {str(int(y)): pair(g, "sunday_disp", "tfl_rate", min_n=6) for y, g in edge.groupby("draft_year")},
        "edge_residual": residual(edge, "sunday_disp", "tfl_rate", ["forty", "combine_weight", "combine_height", "draft_pick"]),
        "edge_leave_one": leave_one(edge, "sunday_disp", "tfl_rate"),
        "named_high_disp": dl40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "nfl_position", "sunday_disp", "tfl_rate", "run_snaps"]
        ]
        .tail(5)
        .to_dict(orient="records"),
        "named_low_disp": dl40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "nfl_position", "sunday_disp", "tfl_rate", "run_snaps"]
        ]
        .head(5)
        .to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
