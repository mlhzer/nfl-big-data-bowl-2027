"""Opponent-adjusted leftover get-off for the Sunday DL board.

Career ≥40 rush snaps stays the primary. Opponent adjustment subtracts the
opponent-season mean get-off of the offense faced. Named leftovers stay
ranked inside EDGE and interior. Do not switch the get-off primary.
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


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3 or d[b].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual_pair(df, feat, y, controls, min_n=15):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < min_n:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def leftovers(g, ycol):
    g = g.dropna(subset=["forty", ycol, "sunday_disp"]).copy()
    med = float(g.forty.median())
    X = sm.add_constant(g[["forty"]], has_constant="add")
    g["resid"] = sm.OLS(g[ycol], X).fit().resid
    hidden = g[(g.forty > med) & (g.resid < 0)].sort_values("resid")
    bust = g[(g.forty < med) & (g.resid > 0)].sort_values("resid", ascending=False)

    def rows(df):
        cols = ["display_name", "draft_year", "nfl_position", "forty", ycol, "resid", "sunday_disp"]
        out = df[cols].head(3).copy()
        for col in ["forty", ycol, "resid", "sunday_disp"]:
            out[col] = num(out[col]).round(3)
        out["draft_year"] = out["draft_year"].astype(int)
        return out.to_dict(orient="records")

    return {"n": int(len(g)), "forty_median": med, "hidden": rows(hidden), "bust": rows(bust)}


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
    opp = merged.groupby(["season", "possession_team"]).player_get_off.mean().rename("opp_get_off").reset_index()
    merged = merged.merge(opp, on=["season", "possession_team"], how="left")
    merged["adj_get_off"] = merged.player_get_off - merged.opp_get_off
    board = merged.groupby("nfl_id").agg(
        rush_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
        adj_get_off=("adj_get_off", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    dl40 = left.merge(board, on="nfl_id")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.rush_snaps >= 40)].copy()
    dl40["edge"] = dl40.nfl_position.isin(EDGE).astype(int)
    complete = dl40.dropna(subset=["sunday_disp", "adj_get_off", "forty"]).copy()
    report = {
        "n": int(len(dl40)),
        "n_complete_forty": int(len(complete)),
        "disp_opp_get_off": pair(dl40, "sunday_disp", "adj_get_off"),
        "opp_get_off_after_forty_pos": residual_pair(
            complete, "sunday_disp", "adj_get_off", ["forty", "edge"]
        ),
        "years": {
            str(int(y)): residual_pair(g, "sunday_disp", "adj_get_off", ["forty", "edge"], min_n=10)
            for y, g in complete.groupby("draft_year")
        },
        "EDGE": leftovers(complete[complete.edge == 1], "adj_get_off"),
        "INTERIOR": leftovers(complete[complete.edge == 0], "adj_get_off"),
    }
    (OUT / "sunday_dl_leftover_opponent_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
