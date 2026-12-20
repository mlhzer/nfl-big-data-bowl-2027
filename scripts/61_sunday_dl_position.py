"""Sunday DL first-second board split by EDGE and interior."""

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
INTERIOR = {"DT", "NT"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def year_links(board, feat, y):
    return {str(int(year)): pair(g, feat, y, min_n=6) for year, g in board.groupby("draft_year")}


def block(board):
    return {
        "n": int(len(board)),
        "disp_get_off": pair(board, "sunday_disp", "mean_get_off"),
        "disp_pressure": pair(board, "sunday_disp", "pressure_rate_def"),
        "years_get_off": year_links(board, "sunday_disp", "mean_get_off"),
        "years_pressure": year_links(board, "sunday_disp", "pressure_rate_def"),
        "median_disp": float(board.sunday_disp.median()) if len(board) else None,
        "median_get_off": float(board.mean_get_off.median()) if len(board) else None,
        "median_pressure": float(board.pressure_rate_def.median()) if len(board) else None,
    }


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
    report = {
        "all": block(dl),
        "edge": block(dl[dl.nfl_position.isin(EDGE)]),
        "interior": block(dl[dl.nfl_position.isin(INTERIOR)]),
    }
    with open(OUT / "sunday_dl_position_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
