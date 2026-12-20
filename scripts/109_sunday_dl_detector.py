"""Detector check for the locked Sunday DL first-second displacement board.

Companion clocks already stored on the play kinematics table are peak speed
in the first second, first-second burst, and time to 2 yards. The primary
stays first-second displacement. Do not switch clocks after seeing outcomes.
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
COMPANIONS = ["disp_1s", "peak_speed_1s", "burst_1s", "time_to_2yds"]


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
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    rush = reg[reg.player_get_off.notna() & reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    rush["player_get_off"] = num(rush.player_get_off)
    rush["got_pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    merged = rush.merge(kin[["game_id", "play_id", "nfl_id"] + COMPANIONS], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id")[COMPANIONS + ["player_get_off", "got_pressure"]].mean().reset_index()
    board = board.rename(columns={"player_get_off": "mean_get_off", "got_pressure": "pressure_rate"})
    snaps = merged.groupby("nfl_id").size().rename("rush_snaps").reset_index()
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    dl40 = left.merge(snaps, on="nfl_id").merge(board, on="nfl_id")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.rush_snaps >= 40)].copy()
    edge = dl40[dl40.nfl_position.isin(EDGE)]
    report = {"n": int(len(dl40)), "primary": "disp_1s"}
    for feat in COMPANIONS:
        report[feat] = {
            "get_off": pair(dl40, feat, "mean_get_off"),
            "pressure": pair(dl40, feat, "pressure_rate"),
            "years_get_off": {str(int(y)): pair(g, feat, "mean_get_off", min_n=6) for y, g in dl40.groupby("draft_year")},
            "edge_get_off": pair(edge, feat, "mean_get_off"),
            "vs_primary": pair(dl40, feat, "disp_1s") if feat != "disp_1s" else {"n": int(len(dl40)), "rho": 1.0, "p": 0.0},
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
