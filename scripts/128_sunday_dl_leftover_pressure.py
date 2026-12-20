"""Leftover Sunday DL pressure after forty, position, and get-off.

Career ≥40 rush snaps stays the primary. Get-off remains the measurement
outcome. Pressure is the less tautological companion. Do not treat a pooled
pressure residual as a 2025 EDGE ranking.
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
    rush["got_pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    merged = rush.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        rush_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
        pressure_rate=("got_pressure", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    dl40 = left.merge(board, on="nfl_id")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.rush_snaps >= 40)].copy()
    dl40["edge"] = dl40.nfl_position.isin(EDGE).astype(int)
    complete = dl40.dropna(subset=["sunday_disp", "pressure_rate", "forty", "mean_get_off"]).copy()
    edge = complete[complete.edge == 1]
    interior = complete[complete.edge == 0]
    report = {
        "n": int(len(dl40)),
        "n_complete": int(len(complete)),
        "pressure_after_forty_pos": residual_pair(complete, "sunday_disp", "pressure_rate", ["forty", "edge"]),
        "pressure_after_forty_pos_get_off": residual_pair(
            complete, "sunday_disp", "pressure_rate", ["forty", "edge", "mean_get_off"]
        ),
        "edge_pressure_after_forty": residual_pair(edge, "sunday_disp", "pressure_rate", ["forty"], min_n=10),
        "interior_pressure_after_forty": residual_pair(
            interior, "sunday_disp", "pressure_rate", ["forty"], min_n=10
        ),
        "years": {
            str(int(y)): residual_pair(g, "sunday_disp", "pressure_rate", ["forty", "edge"], min_n=10)
            for y, g in complete.groupby("draft_year")
        },
        "edge_2025": residual_pair(
            edge[edge.draft_year == 2025], "sunday_disp", "pressure_rate", ["forty"], min_n=8
        ),
    }
    (OUT / "sunday_dl_leftover_pressure_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
