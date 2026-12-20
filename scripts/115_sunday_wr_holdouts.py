"""Holdouts for Sunday WR first-second displacement versus separation.

Locked board is Combine WR with ≥20 targets. Cushion stays the football-sense
control. Do not freeze if leave-one-player, year, or position checks fail.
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
WR_POS = {"WR", "SLOT_WR"}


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
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    rec = reg[reg.lined_up_position.astype(str).isin(WR_POS) & reg.separation_at_pass_forward.notna()].copy()
    rec["sep"] = num(rec.separation_at_pass_forward)
    rec["cushion"] = num(rec.cushion)
    merged = rec.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        targets=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_sep=("sep", "mean"),
        mean_cushion=("cushion", "mean"),
        slot_share=("lined_up_position", lambda s: (s.astype(str) == "SLOT_WR").mean()),
    )
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    left["draft_pick"] = num(left.draft_overall_pick).fillna(270)
    wr = left.merge(board, on="nfl_id").merge(
        outcomes[["nfl_id", "targets", "mean_sep"]].rename(columns={"targets": "outcome_targets", "mean_sep": "outcome_sep"}),
        on="nfl_id",
        how="left",
    )
    wr = wr[(wr.combine_position == "WR") & (wr.outcome_targets.fillna(0) >= 20)].copy()
    wr["mean_sep"] = wr.outcome_sep
    outside = wr[wr.slot_share < 0.5]
    slot = wr[wr.slot_share >= 0.5]
    season = merged.groupby(["nfl_id", "season"]).agg(
        season_targets=("play_id", "size"),
        season_disp=("disp_1s", "mean"),
        season_sep=("sep", "mean"),
        season_cushion=("cushion", "mean"),
    ).reset_index()
    season10 = season.merge(wr[["nfl_id", "draft_year"]], on="nfl_id")
    season10 = season10[season10.season_targets >= 10]
    report = {
        "n": int(len(wr)),
        "disp_iqr": float(wr.sunday_disp.quantile(0.75) - wr.sunday_disp.quantile(0.25)),
        "disp_sep": pair(wr, "sunday_disp", "mean_sep"),
        "disp_cushion": pair(wr, "sunday_disp", "mean_cushion"),
        "forty_sep": pair(wr, "forty", "mean_sep"),
        "sep_after_cushion": residual(wr, "sunday_disp", "mean_sep", ["mean_cushion"]),
        "sep_after_forty": residual(wr, "sunday_disp", "mean_sep", ["forty"]),
        "sep_after_controls": residual(
            wr, "sunday_disp", "mean_sep", ["forty", "combine_weight", "combine_height", "draft_pick"]
        ),
        "sep_after_cushion_forty": residual(wr, "sunday_disp", "mean_sep", ["mean_cushion", "forty"]),
        "leave_one_sep": leave_one(wr, "sunday_disp", "mean_sep"),
        "years_sep": {str(int(y)): pair(g, "sunday_disp", "mean_sep", min_n=6) for y, g in wr.groupby("draft_year")},
        "outside_sep": pair(outside, "sunday_disp", "mean_sep"),
        "slot_sep": pair(slot, "sunday_disp", "mean_sep"),
        "same_season_sep_10": pair(season10, "season_disp", "season_sep"),
        "nfl_seasons_sep_10": {
            str(int(y)): pair(g, "season_disp", "season_sep", min_n=6) for y, g in season10.groupby("season")
        },
        "named_high": wr.sort_values("sunday_disp")[
            ["display_name", "draft_year", "sunday_disp", "mean_sep", "mean_cushion", "slot_share"]
        ]
        .tail(3)
        .to_dict(orient="records"),
        "named_low": wr.sort_values("sunday_disp")[
            ["display_name", "draft_year", "sunday_disp", "mean_sep", "mean_cushion", "slot_share"]
        ]
        .head(3)
        .to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
