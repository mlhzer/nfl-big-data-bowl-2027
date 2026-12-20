"""Holdouts for the locked DL blitz board at ≥40 blitz snaps.

Get-off stays the primary Sunday DL board. Blitz pressure is a companion.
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


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"])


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


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    dl = reg[reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    blitz = dl[as_bool(dl.blitzing)].copy()
    blitz["player_get_off"] = num(blitz.player_get_off)
    blitz["got_pressure"] = blitz.time_to_pressure.notna() | num(blitz.sack).fillna(0).gt(0)
    keys = blitz[["game_id", "play_id", "nfl_id", "player_get_off", "got_pressure"]].drop_duplicates()
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"], how="left")
    board = merged.groupby("nfl_id").agg(
        blitz_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
        pressure_rate=("got_pressure", "mean"),
    )
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    left["draft_pick"] = num(left.draft_overall_pick).fillna(270)
    dl40 = left.merge(board, on="nfl_id")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.blitz_snaps >= 40)].copy()
    edge = dl40[dl40.nfl_position.isin(EDGE)]
    interior = dl40[~dl40.nfl_position.isin(EDGE)]
    report = {
        "dl40_n": int(len(dl40)),
        "get_off_n": int(dl40.mean_get_off.notna().sum()),
        "disp_get_off": pair(dl40, "sunday_disp", "mean_get_off"),
        "disp_pressure": pair(dl40, "sunday_disp", "pressure_rate"),
        "forty_get_off": pair(dl40, "forty", "mean_get_off"),
        "years_get_off": {str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in dl40.groupby("draft_year")},
        "years_pressure": {str(int(y)): pair(g, "sunday_disp", "pressure_rate", min_n=6) for y, g in dl40.groupby("draft_year")},
        "edge_get_off": pair(edge, "sunday_disp", "mean_get_off"),
        "interior_get_off": pair(interior, "sunday_disp", "mean_get_off"),
        "edge_pressure": pair(edge, "sunday_disp", "pressure_rate"),
        "interior_pressure": pair(interior, "sunday_disp", "pressure_rate"),
        "edge_years_pressure": {str(int(y)): pair(g, "sunday_disp", "pressure_rate", min_n=6) for y, g in edge.groupby("draft_year")},
        "pressure_residual": residual(
            dl40, "sunday_disp", "pressure_rate", ["forty", "combine_weight", "combine_height", "draft_pick"]
        ),
        "pressure_after_get_off": residual(dl40, "sunday_disp", "pressure_rate", ["mean_get_off"]),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
