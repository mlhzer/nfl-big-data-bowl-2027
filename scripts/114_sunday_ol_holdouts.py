"""Holdouts for Sunday OL first-second displacement on pass-block snaps.

Locked board is Combine OL with ≥40 pass-block snaps. More early movement
has tracked worse protection. Sack rate stays the OL primary. Do not treat
this Sunday quantity as a set skill if year or team checks fail.
"""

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
OL_POS = {"T", "G", "C"}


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
    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    ol["sack_allowed"] = num(ol.sack_allowed)
    ol["pressure"] = as_bool(ol.pressure_allowed).astype(float)
    merged = ol.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s", "speed_at_snap"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        pass_block_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        sack_rate=("sack_allowed", "mean"),
        pressure_rate=("pressure", "mean"),
        speed_at_snap=("speed_at_snap", "median"),
    )
    team = merged.groupby(["season", "team_abbr"]).sack_allowed.mean().rename("team_sack").reset_index()
    player_team = (
        merged.groupby(["nfl_id", "season", "team_abbr"]).sack_allowed.mean().rename("player_sack").reset_index()
        .merge(team, on=["season", "team_abbr"])
    )
    player_team["adj_sack"] = player_team.player_sack - player_team.team_sack
    adj = player_team.groupby("nfl_id").adj_sack.mean().rename("adj_sack")
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    left["draft_pick"] = num(left.draft_overall_pick).fillna(270)
    ol40 = left.merge(board, on="nfl_id").merge(adj, on="nfl_id", how="left")
    ol40 = ol40[(ol40.combine_position == "OL") & (ol40.pass_block_snaps >= 40)].copy()
    play_board = merged[merged.nfl_id.isin(ol40.nfl_id)]
    season = merged.groupby(["nfl_id", "season"]).agg(
        season_snaps=("play_id", "size"),
        season_disp=("disp_1s", "mean"),
        season_sack=("sack_allowed", "mean"),
        season_pressure=("pressure", "mean"),
    ).reset_index()
    season20 = season.merge(ol40[["nfl_id", "draft_year", "nfl_position"]], on="nfl_id")
    season20 = season20[season20.season_snaps >= 20]
    report = {
        "n": int(len(ol40)),
        "disp_iqr": float(ol40.sunday_disp.quantile(0.75) - ol40.sunday_disp.quantile(0.25)),
        "sack_iqr": float(ol40.sack_rate.quantile(0.75) - ol40.sack_rate.quantile(0.25)),
        "median_speed_at_snap": float(ol40.speed_at_snap.median()),
        "disp_sack": pair(ol40, "sunday_disp", "sack_rate"),
        "disp_pressure": pair(ol40, "sunday_disp", "pressure_rate"),
        "forty_sack": pair(ol40, "forty", "sack_rate"),
        "play_disp_sack": pair(play_board, "disp_1s", "sack_allowed", min_n=20),
        "play_disp_pressure": pair(play_board, "disp_1s", "pressure", min_n=20),
        "sack_after_forty": residual(ol40, "sunday_disp", "sack_rate", ["forty"]),
        "sack_after_controls": residual(
            ol40, "sunday_disp", "sack_rate", ["forty", "combine_weight", "combine_height", "draft_pick"]
        ),
        "team_adjusted_sack": pair(ol40, "sunday_disp", "adj_sack"),
        "leave_one_sack": leave_one(ol40, "sunday_disp", "sack_rate"),
        "years_sack": {str(int(y)): pair(g, "sunday_disp", "sack_rate", min_n=6) for y, g in ol40.groupby("draft_year")},
        "positions_sack": {str(pos): pair(g, "sunday_disp", "sack_rate", min_n=6) for pos, g in ol40.groupby("nfl_position")},
        "same_season_sack_20": pair(season20, "season_disp", "season_sack"),
        "nfl_seasons_sack_20": {
            str(int(y)): pair(g, "season_disp", "season_sack", min_n=6) for y, g in season20.groupby("season")
        },
        "named_high": ol40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "nfl_position", "sunday_disp", "sack_rate", "pressure_rate"]
        ]
        .tail(3)
        .to_dict(orient="records"),
        "named_low": ol40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "nfl_position", "sunday_disp", "sack_rate", "pressure_rate"]
        ]
        .head(3)
        .to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
