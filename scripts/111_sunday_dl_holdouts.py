"""Leave-one-player, forty residual, and team-adjusted checks for Sunday DL.

Locked board is Combine DL with ≥40 regular-season rush snaps. First-second
displacement stays the primary. Get-off is the measurement outcome; pressure
is the less tautological companion.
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
    rush = reg[reg.player_get_off.notna() & reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    rush["player_get_off"] = num(rush.player_get_off)
    rush["got_pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    merged = rush.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s", "speed_at_snap"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        rush_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
        pressure_rate=("got_pressure", "mean"),
        speed_at_snap=("speed_at_snap", "median"),
    )
    team = merged.groupby(["season", "team_abbr"]).got_pressure.mean().rename("team_pressure").reset_index()
    player_team = (
        merged.groupby(["nfl_id", "season", "team_abbr"]).got_pressure.mean().rename("player_pressure").reset_index()
        .merge(team, on=["season", "team_abbr"])
    )
    player_team["adj_pressure"] = player_team.player_pressure - player_team.team_pressure
    adj = player_team.groupby("nfl_id").adj_pressure.mean().rename("adj_pressure")
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    left["draft_pick"] = num(left.draft_overall_pick).fillna(270)
    dl40 = left.merge(board, on="nfl_id").merge(adj, on="nfl_id", how="left")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.rush_snaps >= 40)].copy()
    edge = dl40[dl40.nfl_position.isin(EDGE)]
    interior = dl40[~dl40.nfl_position.isin(EDGE)]
    play_board = merged[merged.nfl_id.isin(dl40.nfl_id)]
    report = {
        "n": int(len(dl40)),
        "disp_iqr": float(dl40.sunday_disp.quantile(0.75) - dl40.sunday_disp.quantile(0.25)),
        "get_off_iqr": float(dl40.mean_get_off.quantile(0.75) - dl40.mean_get_off.quantile(0.25)),
        "pressure_iqr": float(dl40.pressure_rate.quantile(0.75) - dl40.pressure_rate.quantile(0.25)),
        "median_speed_at_snap": float(dl40.speed_at_snap.median()),
        "disp_get_off": pair(dl40, "sunday_disp", "mean_get_off"),
        "disp_pressure": pair(dl40, "sunday_disp", "pressure_rate"),
        "forty_get_off": pair(dl40, "forty", "mean_get_off"),
        "forty_pressure": pair(dl40, "forty", "pressure_rate"),
        "disp_vs_forty": pair(dl40, "sunday_disp", "forty"),
        "play_disp_get_off": pair(play_board, "disp_1s", "player_get_off", min_n=20),
        "play_disp_pressure": pair(play_board, "disp_1s", "got_pressure", min_n=20),
        "get_off_after_forty": residual(dl40, "sunday_disp", "mean_get_off", ["forty"]),
        "get_off_after_controls": residual(
            dl40, "sunday_disp", "mean_get_off", ["forty", "combine_weight", "combine_height", "draft_pick"]
        ),
        "pressure_after_forty": residual(dl40, "sunday_disp", "pressure_rate", ["forty"]),
        "pressure_after_controls": residual(
            dl40, "sunday_disp", "pressure_rate", ["forty", "combine_weight", "combine_height", "draft_pick"]
        ),
        "team_adjusted_pressure": pair(dl40, "sunday_disp", "adj_pressure"),
        "leave_one_get_off": leave_one(dl40, "sunday_disp", "mean_get_off"),
        "leave_one_pressure": leave_one(dl40, "sunday_disp", "pressure_rate"),
        "edge_leave_one_get_off": leave_one(edge, "sunday_disp", "mean_get_off"),
        "interior_leave_one_get_off": leave_one(interior, "sunday_disp", "mean_get_off"),
        "years_get_off_after_forty": {
            str(int(y)): residual(g, "sunday_disp", "mean_get_off", ["forty"], min_n=10)
            for y, g in dl40.groupby("draft_year")
        },
        "named_fast": dl40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "nfl_position", "sunday_disp", "mean_get_off", "pressure_rate"]
        ]
        .tail(3)
        .to_dict(orient="records"),
        "named_slow": dl40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "nfl_position", "sunday_disp", "mean_get_off", "pressure_rate"]
        ]
        .head(3)
        .to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
