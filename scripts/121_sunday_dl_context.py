"""Context holdouts for the locked Sunday DL get-off board.

Career ≥40 rush snaps stays the primary. Rookie-season, opponent-adjusted,
and down splits are companion checks. Do not switch the primary after seeing
these outcomes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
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
    rush["down"] = num(rush.down)
    merged = rush.merge(
        kin[["game_id", "play_id", "nfl_id", "disp_1s"]],
        on=["game_id", "play_id", "nfl_id"],
    )
    opp = merged.groupby(["season", "possession_team"]).player_get_off.mean().rename("opp_get_off").reset_index()
    merged = merged.merge(opp, on=["season", "possession_team"], how="left")
    merged["adj_get_off"] = merged.player_get_off - merged.opp_get_off

    career = merged.groupby("nfl_id").agg(
        rush_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
        adj_get_off=("adj_get_off", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position"]], on="nfl_id", how="left")
    dl40 = left.merge(career, on="nfl_id")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.rush_snaps >= 40)].copy()

    season = merged.groupby(["nfl_id", "season"]).agg(
        season_snaps=("play_id", "size"),
        season_disp=("disp_1s", "mean"),
        season_get_off=("player_get_off", "mean"),
        season_adj=("adj_get_off", "mean"),
    ).reset_index()
    season = season.merge(dl40[["nfl_id", "draft_year", "nfl_position", "sunday_disp"]], on="nfl_id")
    rookie = season[(season.season == season.draft_year) & (season.season_snaps >= 20)].copy()

    early = merged[merged.down.isin([1, 2])].groupby("nfl_id").agg(
        early_snaps=("play_id", "size"),
        early_disp=("disp_1s", "mean"),
        early_get_off=("player_get_off", "mean"),
    )
    late = merged[merged.down.isin([3, 4])].groupby("nfl_id").agg(
        late_snaps=("play_id", "size"),
        late_disp=("disp_1s", "mean"),
        late_get_off=("player_get_off", "mean"),
    )
    down_board = dl40.merge(early, on="nfl_id", how="left").merge(late, on="nfl_id", how="left")
    early20 = down_board[down_board.early_snaps.fillna(0) >= 20]
    late20 = down_board[down_board.late_snaps.fillna(0) >= 20]

    report = {
        "career_n": int(len(dl40)),
        "opp_adjusted_get_off": pair(dl40, "sunday_disp", "adj_get_off"),
        "opp_years": {str(int(y)): pair(g, "sunday_disp", "adj_get_off", min_n=6) for y, g in dl40.groupby("draft_year")},
        "opp_edge": pair(dl40[dl40.nfl_position.isin(EDGE)], "sunday_disp", "adj_get_off"),
        "opp_interior": pair(dl40[~dl40.nfl_position.isin(EDGE)], "sunday_disp", "adj_get_off"),
        "rookie_n": int(len(rookie)),
        "rookie_same_season": pair(rookie, "season_disp", "season_get_off"),
        "rookie_career_disp": pair(rookie, "sunday_disp", "season_get_off"),
        "rookie_years": {
            str(int(y)): pair(g, "season_disp", "season_get_off", min_n=6) for y, g in rookie.groupby("draft_year")
        },
        "early_down_n": int(len(early20)),
        "early_down_get_off": pair(early20, "early_disp", "early_get_off"),
        "late_down_n": int(len(late20)),
        "late_down_get_off": pair(late20, "late_disp", "late_get_off"),
        "early_years": {
            str(int(y)): pair(g, "early_disp", "early_get_off", min_n=6) for y, g in early20.groupby("draft_year")
        },
        "late_years": {
            str(int(y)): pair(g, "late_disp", "late_get_off", min_n=6) for y, g in late20.groupby("draft_year")
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
