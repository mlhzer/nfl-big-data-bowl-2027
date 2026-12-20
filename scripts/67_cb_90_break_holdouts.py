"""Holdout checks for onset-aligned CB 90-degree break time.

Primary clock stays time-to-5. Break time is a football-sense companion: first
frame after onset where |y| moves 1.0 yard from the first-1.5 s post-onset stem.
Season, reliability, detector, and increment checks are required before any
freeze. Do not switch the primary after seeing outcomes.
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


def break_time(g: pd.DataFrame, thresh: float) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    y = d.y.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    post_y = y[onset:]
    stem_y = float(np.nanmedian(post_y[: min(len(post_y), 16)]))
    br = np.where(np.abs(post_y - stem_y) >= thresh)[0]
    trans = int(br[0]) if br.size else np.nan
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
        "break_s": float(trans * 0.1) if np.isfinite(trans) else np.nan,
        "found": bool(br.size),
    }


def season_epa() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    cov = plays[
        (plays.season_type == "REG")
        & plays.lined_up_position.astype(str).isin(DB_POS)
        & plays.coverage_assignment.notna()
        & (plays.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & plays.pass_result.notna()
    ].copy()
    cov["epa"] = num(cov.expected_points_added)
    season = cov.groupby(["nfl_id", "season"]).agg(snaps=("play_id", "size"), coverage_epa=("epa", "mean")).reset_index()
    return season[season.snaps >= 40]


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    events = pd.DataFrame([break_time(g, 1.0) for _, g in tracking.groupby("event_id")])
    player = events.groupby("nfl_id").break_s.mean().reset_index()
    cb = pd.read_csv(OUT / "cb_transition_players.csv").merge(player, on="nfl_id", how="left")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    cb = cb.merge(players[["nfl_id", "draft_overall_pick"]], on="nfl_id", how="left")
    cb = cb.merge(combine[["nfl_id", "combine_weight", "combine_height"]], on="nfl_id", how="left")
    cb["draft_pick"] = num(cb.draft_overall_pick).fillna(270)
    board = cb.dropna(subset=["break_s", "coverage_epa"]).copy()

    rel = []
    for _, g in events.sort_values("attempt").groupby("nfl_id"):
        if g.break_s.notna().sum() >= 2:
            rel.append({"a": float(g.break_s.iloc[0]), "b": float(g.break_s.iloc[1])})

    season = season_epa().merge(board[["nfl_id", "draft_year", "break_s"]], on="nfl_id")
    detector = {}
    for thresh in (0.75, 1.0, 1.5):
        ev = pd.DataFrame([break_time(g, thresh) for _, g in tracking.groupby("event_id")])
        pl = ev.groupby("nfl_id").break_s.mean().reset_index()
        b = cb.drop(columns=["break_s"]).merge(pl, on="nfl_id")
        detector[str(thresh)] = {
            "found_share": float(ev.found.mean()),
            "break_epa": pair(b, "break_s", "coverage_epa"),
            "years": {str(int(y)): pair(g, "break_s", "coverage_epa", min_n=6) for y, g in b.groupby("draft_year")},
        }

    loo = []
    for i in board.index:
        rec = pair(board.drop(i), "break_s", "coverage_epa")
        if rec["rho"] is not None:
            loo.append(rec["rho"])

    report = {
        "n": int(len(board)),
        "break_found_share": float(events.found.mean()),
        "attempt_reliability": pair(pd.DataFrame(rel), "a", "b") if rel else {"n": 0, "rho": None, "p": None},
        "n_two_attempt_players": int((events.groupby("nfl_id").size() >= 2).sum()),
        "break_epa": pair(board, "break_s", "coverage_epa"),
        "break_forty": pair(board, "break_s", "forty"),
        "years_career_epa": {str(int(y)): pair(g, "break_s", "coverage_epa", min_n=6) for y, g in board.groupby("draft_year")},
        "increment_epa": residual(board, "break_s", "coverage_epa", ["forty", "combine_weight", "combine_height", "draft_pick"]),
        "season_epa": {
            f"{int(d)}_{int(s)}": pair(g, "break_s", "coverage_epa", min_n=6)
            for (d, s), g in season.groupby(["draft_year", "season"])
        },
        "loo_rho_min": float(min(loo)) if loo else None,
        "loo_rho_max": float(max(loo)) if loo else None,
        "detector": detector,
        "note": "Break time is onset-aligned. The locked primary remains onset time-to-5.",
    }
    with open(OUT / "cb_90_break_holdout_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
