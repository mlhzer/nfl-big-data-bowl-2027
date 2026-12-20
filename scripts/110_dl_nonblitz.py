"""Non-blitz get-off companion for the Sunday DL board.

Locked snap set is regular-season DL get-off snaps with blitzing false.
The ≥40 board is reported first. A thinner board is not used to replace it.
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


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"])


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3 or d[b].nunique() < 2:
        return {"n": int(len(d)), "rho": None, "p": None, "y_unique": int(d[b].nunique()) if len(d) else 0}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def board_for(merged, players, combine, min_snaps: int) -> pd.DataFrame:
    board = merged.groupby("nfl_id").agg(
        snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
        pressure_rate=("got_pressure", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    use = left.merge(board, on="nfl_id")
    return use[(use.combine_position == "DL") & (use.snaps >= min_snaps)].copy()


def summarize(df: pd.DataFrame) -> dict:
    edge = df[df.nfl_position.isin(EDGE)]
    return {
        "n": int(len(df)),
        "disp_get_off": pair(df, "sunday_disp", "mean_get_off"),
        "disp_pressure": pair(df, "sunday_disp", "pressure_rate"),
        "years_get_off": {str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in df.groupby("draft_year")},
        "years_pressure": {str(int(y)): pair(g, "sunday_disp", "pressure_rate", min_n=6) for y, g in df.groupby("draft_year")},
        "edge_get_off": pair(edge, "sunday_disp", "mean_get_off"),
        "edge_pressure": pair(edge, "sunday_disp", "pressure_rate"),
        "edge_years_pressure": {str(int(y)): pair(g, "sunday_disp", "pressure_rate", min_n=6) for y, g in edge.groupby("draft_year")},
    }


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    rush = reg[reg.player_get_off.notna() & reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    rush["player_get_off"] = num(rush.player_get_off)
    rush["got_pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    non = rush[~as_bool(rush.blitzing)].copy()
    merged = non.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    report = {
        "nonblitz_rows": int(len(merged)),
        "ge40": summarize(board_for(merged, players, combine, 40)),
        "ge20": summarize(board_for(merged, players, combine, 20)),
        "note": "The ≥40 non-blitz board is the locked companion. The ≥20 board is reported only as sample size.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
