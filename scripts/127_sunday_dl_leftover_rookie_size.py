"""Rookie-season and size leftover get-off for the Sunday DL board.

Career ≥40 rush snaps stays the primary. Rookie leftovers use draft-year
rush snaps with at least 20 snaps. Size controls are forty, EDGE/interior,
and Combine weight. Do not switch the get-off primary.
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


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    rush = plays[
        plays.season_type.eq("REG")
        & plays.player_get_off.notna()
        & plays.lined_up_position.astype(str).isin(DL_POS)
    ].copy()
    rush["player_get_off"] = num(rush.player_get_off)
    merged = rush.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    career = merged.groupby("nfl_id").agg(
        rush_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
    )
    season = merged.groupby(["nfl_id", "season"]).agg(
        season_snaps=("play_id", "size"),
        season_disp=("disp_1s", "mean"),
        season_get_off=("player_get_off", "mean"),
    ).reset_index()
    left = players.merge(
        combine[["nfl_id", "combine_position", "forty", "combine_weight", "combine_height"]],
        on="nfl_id",
        how="left",
    )
    dl40 = left.merge(career, on="nfl_id")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.rush_snaps >= 40)].copy()
    dl40["edge"] = dl40.nfl_position.isin(EDGE).astype(int)
    complete = dl40.dropna(subset=["sunday_disp", "mean_get_off", "forty"]).copy()
    rookie = season.merge(dl40[["nfl_id", "draft_year", "forty", "edge", "combine_weight"]], on="nfl_id")
    rookie = rookie[(rookie.season == rookie.draft_year) & (rookie.season_snaps >= 20)].copy()
    report = {
        "career_n": int(len(dl40)),
        "size_after_forty_pos_weight": residual_pair(
            complete, "sunday_disp", "mean_get_off", ["forty", "edge", "combine_weight"]
        ),
        "size_after_controls": residual_pair(
            complete,
            "sunday_disp",
            "mean_get_off",
            ["forty", "edge", "combine_weight", "combine_height"],
        ),
        "rookie_n": int(len(rookie)),
        "rookie_same_season_after_forty_pos": residual_pair(
            rookie, "season_disp", "season_get_off", ["forty", "edge"], min_n=15
        ),
        "rookie_years": {
            str(int(y)): residual_pair(g, "season_disp", "season_get_off", ["forty", "edge"], min_n=10)
            for y, g in rookie.groupby("draft_year")
        },
    }
    (OUT / "sunday_dl_leftover_rookie_size_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
