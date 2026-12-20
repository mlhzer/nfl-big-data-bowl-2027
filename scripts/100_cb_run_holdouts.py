"""Follow-up holdouts for CB run-support assist rate.

Coverage EPA stays the CB primary. Assist rate is a run-support companion.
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
CB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}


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


def leave_one(df, a, b) -> dict:
    d = df[[a, b, "nfl_id"]].dropna()
    rhos = [float(spearmanr(d.loc[d.nfl_id != nfl_id, a], d.loc[d.nfl_id != nfl_id, b])[0]) for nfl_id in d.nfl_id]
    return {"n": int(len(d)), "min": min(rhos), "max": max(rhos)} if rhos else {"n": 0}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    cov = reg[reg.lined_up_position.astype(str).isin(CB_POS) & reg.pass_result.isna()].copy()
    cov["assist"] = as_bool(cov.assist).astype(float)
    keys = cov[["game_id", "play_id", "nfl_id", "season", "team_abbr", "assist"]].drop_duplicates()
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        assist_rate=("assist", "mean"),
    )
    team = merged.groupby(["season", "team_abbr"]).assist.mean().rename("team_assist").reset_index()
    player_team = (
        merged.groupby(["nfl_id", "season", "team_abbr"]).assist.mean().rename("player_assist").reset_index()
        .merge(team, on=["season", "team_abbr"])
    )
    player_team["adj_assist"] = player_team.player_assist - player_team.team_assist
    adj = player_team.groupby("nfl_id").adj_assist.mean().reset_index()
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    left["draft_pick"] = num(left.draft_overall_pick).fillna(270)
    cb40 = left.merge(board, on="nfl_id").merge(adj, on="nfl_id", how="left")
    cb40 = cb40[(cb40.nfl_position.eq("CB")) & (cb40.run_snaps >= 40)].copy()
    report = {
        "n": int(len(cb40)),
        "assist_iqr": float(cb40.assist_rate.quantile(0.75) - cb40.assist_rate.quantile(0.25)),
        "assist_median": float(cb40.assist_rate.median()),
        "residual": residual(cb40, "sunday_disp", "assist_rate", ["forty", "combine_weight", "combine_height", "draft_pick"]),
        "team_adjusted": pair(cb40, "sunday_disp", "adj_assist"),
        "leave_one": leave_one(cb40, "sunday_disp", "assist_rate"),
        "named_high": cb40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "sunday_disp", "assist_rate", "run_snaps"]
        ]
        .tail(4)
        .to_dict(orient="records"),
        "named_low": cb40.sort_values("sunday_disp")[
            ["display_name", "draft_year", "sunday_disp", "assist_rate", "run_snaps"]
        ]
        .head(4)
        .to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
