"""Safety run-support board with the Sunday clock locked before outcomes.

Run snaps are regular-season HIGH_SAFETY / BOX_SAFETY snaps with no pass
result. Coverage EPA stays unused here. Do not recut after seeing rates.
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
SAFETY_POS = {"HIGH_SAFETY", "BOX_SAFETY"}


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
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    saf = reg[reg.lined_up_position.astype(str).isin(SAFETY_POS) & reg.pass_result.isna()].copy()
    saf["tackle"] = as_bool(saf.tackle).astype(float)
    saf["assist"] = as_bool(saf.assist).astype(float)
    keys = saf[["game_id", "play_id", "nfl_id", "season", "team_abbr", "tackle", "assist"]].drop_duplicates()
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        tackle_rate=("tackle", "mean"),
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
    use = left.merge(board, on="nfl_id").merge(adj, on="nfl_id", how="left")
    # Locked board: nfl_position in safety family and >=40 run snaps.
    safety_pos = {"FS", "SS", "S", "SAF"}
    board40 = use[use.nfl_position.astype(str).isin(safety_pos) & (use.run_snaps >= 40)].copy()
    report = {
        "run_rows": int(len(merged)),
        "nfl_positions": sorted(players.nfl_position.dropna().astype(str).unique()),
        "safety_n": int(len(board40)),
        "position_counts": board40.nfl_position.value_counts().to_dict() if len(board40) else {},
        "disp_median": float(board40.sunday_disp.median()) if len(board40) else None,
        "sunday_tackle": pair(board40, "sunday_disp", "tackle_rate"),
        "sunday_assist": pair(board40, "sunday_disp", "assist_rate"),
        "years_tackle": {str(int(y)): pair(g, "sunday_disp", "tackle_rate", min_n=6) for y, g in board40.groupby("draft_year")} if len(board40) else {},
        "years_assist": {str(int(y)): pair(g, "sunday_disp", "assist_rate", min_n=6) for y, g in board40.groupby("draft_year")} if len(board40) else {},
        "residual_assist": residual(board40, "sunday_disp", "assist_rate", ["forty", "combine_weight", "combine_height", "draft_pick"]) if len(board40) else {},
        "team_adjusted_assist": pair(board40, "sunday_disp", "adj_assist"),
        "forty_assist": pair(board40, "forty", "assist_rate"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
