"""Down and score-state leftover get-off for the Sunday DL board.

Career ≥40 rush snaps stays the primary. Companion boards stay inside that
career set. Leftover residual is displacement vs get-off after forty and
EDGE/interior. Do not switch the get-off primary.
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


def residual_pair(df, feat, y, controls, min_n=15):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < min_n:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def split_board(merged, players, combine, allowed, min_snaps):
    career = merged.groupby("nfl_id").agg(
        snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    board = left.merge(career, on="nfl_id")
    board = board[
        (board.combine_position == "DL") & (board.snaps >= min_snaps) & board.nfl_id.isin(allowed)
    ].copy()
    board["edge"] = board.nfl_position.isin(EDGE).astype(int)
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
    rush = plays[
        plays.season_type.eq("REG")
        & plays.player_get_off.notna()
        & plays.lined_up_position.astype(str).isin(DL_POS)
    ].copy()
    rush["player_get_off"] = num(rush.player_get_off)
    rush["down"] = num(rush.down)
    rush["quarter"] = num(rush.quarter)
    rush["week"] = num(rush.week)
    home = rush.team_abbr.eq(rush.home_team_abbr)
    rush["team_score"] = num(rush.pre_snap_home_score).where(home, num(rush.pre_snap_visitor_score))
    rush["opp_score"] = num(rush.pre_snap_visitor_score).where(home, num(rush.pre_snap_home_score))
    rush["margin"] = (rush.team_score - rush.opp_score).abs()
    merged = rush.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])

    career = split_board(merged, players, combine, set(merged.nfl_id), 40)
    allowed = set(career.nfl_id)
    splits = {
        "early_downs": split_board(merged[merged.down.isin([1, 2])], players, combine, allowed, 20),
        "passing_downs": split_board(merged[merged.down.isin([3, 4])], players, combine, allowed, 20),
        "close": split_board(merged[merged.margin <= 8], players, combine, allowed, 20),
        "blowout": split_board(merged[merged.margin >= 17], players, combine, allowed, 15),
        "q1": split_board(merged[merged.quarter == 1], players, combine, allowed, 10),
        "q4": split_board(merged[merged.quarter == 4], players, combine, allowed, 10),
        "weeks_1_9": split_board(merged[merged.week.between(1, 9)], players, combine, allowed, 20),
        "weeks_10_18": split_board(merged[merged.week.between(10, 18)], players, combine, allowed, 20),
    }
    report = {
        name: {
            "n": int(len(board)),
            "leftover": residual_pair(board, "sunday_disp", "mean_get_off", ["forty", "edge"], min_n=10),
            "years": {
                str(int(y)): residual_pair(g, "sunday_disp", "mean_get_off", ["forty", "edge"], min_n=8)
                for y, g in board.groupby("draft_year")
            },
        }
        for name, board in splits.items()
    }
    (OUT / "sunday_dl_leftover_context_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
