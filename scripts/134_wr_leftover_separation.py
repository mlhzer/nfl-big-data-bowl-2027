"""WR leftover separation after cushion and forty.

Locked board is Combine WR with at least 20 targets. Sunday first-second
displacement stays the movement clock. Do not freeze if year leftovers fail.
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
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    rec = plays[
        plays.season_type.eq("REG")
        & plays.lined_up_position.astype(str).isin(WR_POS)
        & plays.separation_at_pass_forward.notna()
    ].copy()
    rec["cushion"] = num(rec.cushion)
    merged = rec.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        sunday_disp=("disp_1s", "mean"),
        mean_cushion=("cushion", "mean"),
        slot_share=("lined_up_position", lambda s: (s.astype(str) == "SLOT_WR").mean()),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    wr = left.merge(board, on="nfl_id").merge(
        outcomes[["nfl_id", "targets", "mean_sep"]],
        on="nfl_id",
        how="left",
    )
    wr = wr[(wr.combine_position == "WR") & (wr.targets.fillna(0) >= 20)].copy()
    complete = wr.dropna(subset=["sunday_disp", "mean_sep", "forty", "mean_cushion"]).copy()
    report = {
        "n": int(len(wr)),
        "n_complete": int(len(complete)),
        "sep_after_forty": residual_pair(complete, "sunday_disp", "mean_sep", ["forty"]),
        "sep_after_cushion_forty": residual_pair(
            complete, "sunday_disp", "mean_sep", ["mean_cushion", "forty"]
        ),
        "years_after_cushion_forty": {
            str(int(y)): residual_pair(g, "sunday_disp", "mean_sep", ["mean_cushion", "forty"], min_n=8)
            for y, g in complete.groupby("draft_year")
        },
        "outside": residual_pair(
            complete[complete.slot_share < 0.5],
            "sunday_disp",
            "mean_sep",
            ["mean_cushion", "forty"],
            min_n=10,
        ),
        "slot": residual_pair(
            complete[complete.slot_share >= 0.5],
            "sunday_disp",
            "mean_sep",
            ["mean_cushion", "forty"],
            min_n=8,
        ),
    }
    (OUT / "wr_leftover_separation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
