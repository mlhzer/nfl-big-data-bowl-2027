"""Holdouts for Sunday CB first-second displacement versus coverage EPA.

Locked board is nfl_position CB with ≥40 coverage pass snaps. Coverage EPA
stays the CB primary. Do not freeze if 2023 or leave-one-player checks fail.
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
CB_POS = {"CB", "SLOT_CB"}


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
    cov = reg[
        reg.lined_up_position.astype(str).isin(CB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ].copy()
    cov["epa"] = num(cov.expected_points_added)
    merged = cov.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        sunday_disp=("disp_1s", "mean"),
        slot_share=("lined_up_position", lambda s: (s.astype(str) == "SLOT_CB").mean()),
    )
    locked = pd.read_csv(OUT / "cb_transition_players.csv")
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    left["draft_pick"] = num(left.draft_overall_pick).fillna(270)
    cb40 = locked.merge(board, on="nfl_id").merge(
        left[["nfl_id", "combine_weight", "combine_height", "draft_pick", "nfl_position"]],
        on="nfl_id",
        how="left",
    )
    cb40 = cb40[cb40.cov_pass_snaps.fillna(0) >= 40].copy()
    play_cov = reg[
        reg.lined_up_position.astype(str).isin(CB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ].copy()
    play_cov["epa"] = num(play_cov.expected_points_added)
    play_board = play_cov.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    play_board = play_board[play_board.nfl_id.isin(cb40.nfl_id)]
    season_epa = play_cov.groupby(["nfl_id", "season"]).epa.mean().rename("season_epa").reset_index()
    season = merged.groupby(["nfl_id", "season"]).agg(
        season_snaps=("play_id", "size"),
        season_disp=("disp_1s", "mean"),
    ).reset_index().merge(season_epa, on=["nfl_id", "season"], how="left")
    season20 = season.merge(cb40[["nfl_id", "draft_year"]], on="nfl_id")
    season20 = season20[season20.season_snaps >= 20]
    report = {
        "n": int(len(cb40)),
        "disp_iqr": float(cb40.sunday_disp.quantile(0.75) - cb40.sunday_disp.quantile(0.25)),
        "disp_epa": pair(cb40, "sunday_disp", "coverage_epa"),
        "forty_epa": pair(cb40, "forty", "coverage_epa"),
        "play_disp_epa": pair(play_board, "disp_1s", "epa", min_n=20),
        "epa_after_forty": residual(cb40, "sunday_disp", "coverage_epa", ["forty"]),
        "epa_after_controls": residual(
            cb40, "sunday_disp", "coverage_epa", ["forty", "combine_weight", "combine_height", "draft_pick"]
        ),
        "leave_one_epa": leave_one(cb40, "sunday_disp", "coverage_epa"),
        "years_epa": {str(int(y)): pair(g, "sunday_disp", "coverage_epa", min_n=6) for y, g in cb40.groupby("draft_year")},
        "outside_epa": pair(cb40[cb40.slot_share < 0.5], "sunday_disp", "coverage_epa"),
        "slot_epa": pair(cb40[cb40.slot_share >= 0.5], "sunday_disp", "coverage_epa"),
        "same_season_epa_20": pair(season20, "season_disp", "season_epa"),
        "nfl_seasons_epa_20": {
            str(int(y)): pair(g, "season_disp", "season_epa", min_n=6) for y, g in season20.groupby("season")
        },
        "named_high": cb40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "sunday_disp", "coverage_epa", "slot_share"]
        ]
        .tail(3)
        .to_dict(orient="records"),
        "named_low": cb40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "sunday_disp", "coverage_epa", "slot_share"]
        ]
        .head(3)
        .to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
