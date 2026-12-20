"""Season splits for the locked Sunday DL first-second board.

Career ≥40 rush snaps stays the primary board. Season boards use ≥20 rush
snaps in that NFL season. Do not switch the career primary after seeing
these splits.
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
    rush["got_pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    merged = rush.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    career = merged.groupby("nfl_id").agg(
        rush_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
        pressure_rate=("got_pressure", "mean"),
    )
    season = merged.groupby(["nfl_id", "season"]).agg(
        season_snaps=("play_id", "size"),
        season_disp=("disp_1s", "mean"),
        season_get_off=("player_get_off", "mean"),
        season_pressure=("got_pressure", "mean"),
    ).reset_index()
    left = players.merge(combine[["nfl_id", "combine_position"]], on="nfl_id", how="left")
    career_board = left.merge(career, on="nfl_id")
    career_board = career_board[(career_board.combine_position == "DL") & (career_board.rush_snaps >= 40)].copy()
    season_board = season.merge(career_board[["nfl_id", "draft_year", "nfl_position", "sunday_disp", "mean_get_off"]], on="nfl_id")
    season20 = season_board[season_board.season_snaps >= 20].copy()
    season40 = season_board[season_board.season_snaps >= 40].copy()
    class_2023 = career_board[career_board.draft_year == 2023]
    report = {
        "career_n": int(len(career_board)),
        "season20_n": int(len(season20)),
        "season40_n": int(len(season40)),
        "same_season_disp_get_off_20": pair(season20, "season_disp", "season_get_off"),
        "same_season_disp_pressure_20": pair(season20, "season_disp", "season_pressure"),
        "same_season_disp_get_off_40": pair(season40, "season_disp", "season_get_off"),
        "same_season_disp_pressure_40": pair(season40, "season_disp", "season_pressure"),
        "nfl_seasons_get_off_20": {
            str(int(y)): pair(g, "season_disp", "season_get_off", min_n=6) for y, g in season20.groupby("season")
        },
        "nfl_seasons_pressure_20": {
            str(int(y)): pair(g, "season_disp", "season_pressure", min_n=6) for y, g in season20.groupby("season")
        },
        "edge_season_get_off_20": pair(season20[season20.nfl_position.isin(EDGE)], "season_disp", "season_get_off"),
        "interior_season_get_off_20": pair(season20[~season20.nfl_position.isin(EDGE)], "season_disp", "season_get_off"),
        "class_2023_career_disp_vs_season_get_off": {},
        "disp_stability": {},
    }
    for nfl_season, g in season20[season20.nfl_id.isin(class_2023.nfl_id)].groupby("season"):
        report["class_2023_career_disp_vs_season_get_off"][str(int(nfl_season))] = pair(g, "sunday_disp", "season_get_off", min_n=6)
        report["class_2023_career_disp_vs_season_get_off"][str(int(nfl_season)) + "_pressure"] = pair(
            g, "sunday_disp", "season_pressure", min_n=6
        )
    wide = season20.pivot(index="nfl_id", columns="season", values="season_disp")
    years = [c for c in wide.columns]
    for i, a in enumerate(years):
        for b in years[i + 1 :]:
            both = wide[[a, b]].dropna()
            if len(both) >= 8:
                rho, p = spearmanr(both[a], both[b])
                report["disp_stability"][f"{int(a)}_{int(b)}"] = {"n": int(len(both)), "rho": float(rho), "p": float(p)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
