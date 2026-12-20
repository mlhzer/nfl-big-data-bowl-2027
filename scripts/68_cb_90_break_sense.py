"""Named, IQR, Sunday, and residual checks for onset-aligned CB 90 break time.

Primary clock stays onset time-to-5. Break time is the football-sense companion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DRILL = "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"
DB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    if not np.isfinite(rho):
        return {"n": int(len(d)), "rho": None, "p": None}
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual(df, feat, y, controls):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < 15:
        return {"n": int(len(use))}
    rx = sm.OLS(use[feat], sm.add_constant(use[controls], has_constant="add")).fit().resid
    ry = sm.OLS(use[y], sm.add_constant(use[controls], has_constant="add")).fit().resid
    rho, p = spearmanr(rx, ry)
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    y = d.y.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    post_s = s[onset:]
    post_y = y[onset:]
    t5 = np.where(post_s >= 5.0)[0]
    stem_y = float(np.nanmedian(post_y[: min(len(post_y), 16)]))
    br = np.where(np.abs(post_y - stem_y) >= 1.0)[0]
    trans = int(br[0]) if br.size else np.nan
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "break_s": float(trans * 0.1) if np.isfinite(trans) else np.nan,
        "onset_s": float(onset * 0.1),
    }


def sunday_cb() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    cov = plays[
        (plays.season_type == "REG")
        & plays.lined_up_position.astype(str).isin(DB_POS)
        & plays.coverage_assignment.notna()
        & (plays.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & plays.pass_result.notna()
    ]
    merged = kin.merge(cov[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
    return merged.groupby("nfl_id").agg(sunday_disp=("disp_1s", "mean"), sunday_plays=("play_id", "size")).reset_index()


def names(df, cols, n=5):
    return df[cols].head(n).to_dict(orient="records")


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    player = events.groupby("nfl_id")[["time_to_5", "break_s", "onset_s"]].mean().reset_index()
    cb = pd.read_csv(OUT / "cb_transition_players.csv").merge(player, on="nfl_id", how="left")
    cb = cb.merge(sunday_cb(), on="nfl_id", how="left")
    board = cb.dropna(subset=["break_s", "coverage_epa"]).copy()
    cols = ["display_name", "draft_year", "break_s", "time_to_5", "onset_s", "coverage_epa", "completion_allowed", "sunday_disp"]
    iqr = {}
    for year, g in board.groupby("draft_year"):
        iqr[str(int(year))] = {
            "break_iqr": float(g.break_s.quantile(0.75) - g.break_s.quantile(0.25)),
            "t5_iqr": float(g.time_to_5.quantile(0.75) - g.time_to_5.quantile(0.25)),
            "median_break": float(g.break_s.median()),
            "median_t5": float(g.time_to_5.median()),
            "median_onset": float(g.onset_s.median()),
        }
    y2023 = board[board.draft_year == 2023].sort_values("break_s")
    report = {
        "n": int(len(board)),
        "t5_vs_break": pair(board, "time_to_5", "break_s"),
        "break_completion": pair(board, "break_s", "completion_allowed"),
        "break_sunday": pair(board, "break_s", "sunday_disp"),
        "t5_sunday": pair(board, "time_to_5", "sunday_disp"),
        "years_sunday": {str(int(y)): pair(g, "break_s", "sunday_disp", min_n=6) for y, g in board.groupby("draft_year")},
        "t5_after_break": residual(board, "time_to_5", "coverage_epa", ["break_s"]),
        "break_after_t5": residual(board, "break_s", "coverage_epa", ["time_to_5"]),
        "iqr": iqr,
        "slowest_break": names(board.sort_values("break_s", ascending=False), cols),
        "fastest_break": names(board.sort_values("break_s", ascending=True), cols),
        "slow_half_mean_epa": float(board.loc[board.break_s >= board.break_s.median(), "coverage_epa"].mean()),
        "fast_half_mean_epa": float(board.loc[board.break_s < board.break_s.median(), "coverage_epa"].mean()),
        "y2023_named": names(y2023, cols, n=len(y2023)),
        "note": "Break time and time-to-5 share the onset origin.",
    }
    with open(OUT / "cb_90_break_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
