"""Score-state and quarter holdouts for Sunday DL get-off.

Career ≥40 rush snaps stays the primary. Close-game, blowout, and quarter
splits are companion checks. Do not switch the primary after seeing outcomes.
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


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def board_from(merged, players, combine, min_snaps, allowed=None):
    career = merged.groupby("nfl_id").agg(
        snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position"]], on="nfl_id", how="left")
    board = left.merge(career, on="nfl_id")
    board = board[(board.combine_position == "DL") & (board.snaps >= min_snaps)].copy()
    if allowed is not None:
        board = board[board.nfl_id.isin(allowed)].copy()
    return board


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(
        games[["game_id", "season", "season_type", "week", "home_team_abbr", "visitor_team_abbr"]],
        on="game_id",
    )
    reg = plays[plays.season_type.eq("REG")].copy()
    rush = reg[reg.player_get_off.notna() & reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    rush["player_get_off"] = num(rush.player_get_off)
    rush["quarter"] = num(rush.quarter)
    home = rush.team_abbr.eq(rush.home_team_abbr)
    rush["team_score"] = num(rush.pre_snap_home_score).where(home, num(rush.pre_snap_visitor_score))
    rush["opp_score"] = num(rush.pre_snap_visitor_score).where(home, num(rush.pre_snap_home_score))
    rush["margin"] = rush.team_score - rush.opp_score
    merged = rush.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])

    career = board_from(merged, players, combine, 40)
    allowed = set(career.nfl_id)
    close = board_from(merged[merged.margin.abs() <= 8], players, combine, 20, allowed)
    blow = board_from(merged[merged.margin.abs() >= 17], players, combine, 15, allowed)
    q1 = board_from(merged[merged.quarter.eq(1)], players, combine, 10, allowed)
    q4 = board_from(merged[merged.quarter.eq(4)], players, combine, 10, allowed)
    report = {
        "close_n": int(len(close)),
        "close_get_off": pair(close, "sunday_disp", "mean_get_off"),
        "close_years": {str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in close.groupby("draft_year")},
        "blowout_n": int(len(blow)),
        "blowout_get_off": pair(blow, "sunday_disp", "mean_get_off"),
        "blowout_years": {str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in blow.groupby("draft_year")},
        "q1_n": int(len(q1)),
        "q1_get_off": pair(q1, "sunday_disp", "mean_get_off"),
        "q4_n": int(len(q4)),
        "q4_get_off": pair(q4, "sunday_disp", "mean_get_off"),
        "q1_years": {str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in q1.groupby("draft_year")},
        "q4_years": {str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in q4.groupby("draft_year")},
    }
    if "week" in merged.columns:
        early = board_from(merged[num(merged.week) <= 9], players, combine, 20, allowed)
        late = board_from(merged[num(merged.week) >= 10], players, combine, 20, allowed)
        report["weeks_1_9_n"] = int(len(early))
        report["weeks_1_9_get_off"] = pair(early, "sunday_disp", "mean_get_off")
        report["weeks_10_18_n"] = int(len(late))
        report["weeks_10_18_get_off"] = pair(late, "sunday_disp", "mean_get_off")
        report["weeks_1_9_years"] = {
            str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in early.groupby("draft_year")
        }
        report["weeks_10_18_years"] = {
            str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in late.groupby("draft_year")
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
