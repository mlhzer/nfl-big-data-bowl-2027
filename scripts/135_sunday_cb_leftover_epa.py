"""Sunday CB leftover coverage EPA after the official forty.

Locked board is CB with at least 40 coverage pass snaps. Sunday first-second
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
CB_POS = {"CB", "SLOT_CB"}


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
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    cov = plays[
        plays.season_type.eq("REG")
        & plays.lined_up_position.astype(str).isin(CB_POS)
        & plays.coverage_assignment.notna()
        & (plays.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & plays.pass_result.notna()
    ].copy()
    merged = cov.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        sunday_disp=("disp_1s", "mean"),
        slot_share=("lined_up_position", lambda s: (s.astype(str) == "SLOT_CB").mean()),
    )
    locked = pd.read_csv(OUT / "cb_transition_players.csv")
    cb40 = locked.merge(board, on="nfl_id")
    cb40 = cb40[cb40.cov_pass_snaps.fillna(0) >= 40].copy()
    complete = cb40.dropna(subset=["sunday_disp", "coverage_epa", "forty"]).copy()
    report = {
        "n": int(len(cb40)),
        "n_complete": int(len(complete)),
        "epa_after_forty": residual_pair(complete, "sunday_disp", "coverage_epa", ["forty"]),
        "years": {
            str(int(y)): residual_pair(g, "sunday_disp", "coverage_epa", ["forty"], min_n=8)
            for y, g in complete.groupby("draft_year")
        },
        "outside": residual_pair(
            complete[complete.slot_share < 0.5], "sunday_disp", "coverage_epa", ["forty"], min_n=10
        ),
        "slot": residual_pair(
            complete[complete.slot_share >= 0.5], "sunday_disp", "coverage_epa", ["forty"], min_n=8
        ),
    }
    (OUT / "sunday_cb_leftover_epa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
