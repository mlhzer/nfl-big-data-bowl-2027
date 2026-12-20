"""Football-sense audit of the unfrozen CB 45-degree clock.

Locked question, from traces before outcomes: is clip-start time-to-5 a
transition clock, or straight-stem acceleration before the break?
The y-break is the first frame where |y| has moved 1.0 yard from the median y
of the first 1.5 s. Companion clocks are locked from that geometry. Do not
switch the primary after seeing outcomes.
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
DRILL = "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"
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
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    t5 = np.where(s >= 5.0)[0]
    t5i = int(t5[0]) if t5.size else None
    stem_y = float(np.nanmedian(y[: min(len(y), 16)]))
    ybrk = np.where(np.abs(y - stem_y) >= 1.0)[0]
    bri = int(ybrk[0]) if ybrk.size else None
    burst = np.nan
    if bri is not None and bri + 10 < len(x):
        burst = float(np.hypot(x[bri + 10] - x[bri], y[bri + 10] - y[bri]))
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
        "t5_clip": float(t5i * 0.1) if t5i is not None else np.nan,
        "y_break_clip": float(bri * 0.1) if bri is not None else np.nan,
        "onset_s": float(onset * 0.1),
        "y_at_t5": float(abs(y[t5i] - stem_y)) if t5i is not None else np.nan,
        "x_disp_t5": float(abs(x[t5i] - x[0])) if t5i is not None else np.nan,
        "t5_before_break": bool(t5i is not None and bri is not None and t5i < bri),
        "straight_at_t5": bool(t5i is not None and abs(y[t5i] - stem_y) < 1.0),
        "post_break_burst": burst,
        "found_break": bool(ybrk.size),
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


def reliability(events, col):
    rel = []
    for _, g in events.sort_values("attempt").groupby("nfl_id"):
        if g[col].notna().sum() >= 2:
            rel.append({"a": float(g[col].iloc[0]), "b": float(g[col].iloc[1])})
    return pair(pd.DataFrame(rel), "a", "b") if rel else {"n": 0, "rho": None, "p": None}


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    player = (
        events.groupby("nfl_id")[["t5_clip", "y_break_clip", "post_break_burst", "y_at_t5", "x_disp_t5"]]
        .mean()
        .reset_index()
    )
    cb = pd.read_csv(OUT / "cb_transition_players.csv").merge(player, on="nfl_id", how="left")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    cb = cb.merge(players[["nfl_id", "draft_overall_pick"]], on="nfl_id", how="left")
    cb = cb.merge(combine[["nfl_id", "combine_weight", "combine_height"]], on="nfl_id", how="left")
    cb["draft_pick"] = num(cb.draft_overall_pick).fillna(270)
    board = cb.dropna(subset=["t5_clip", "coverage_epa"]).copy()
    season = season_epa().merge(board[["nfl_id", "draft_year", "y_break_clip", "post_break_burst"]], on="nfl_id")

    report = {
        "n_events": int(len(events)),
        "found_break_share": float(events.found_break.mean()),
        "median_locked_t5": float(events.t5_clip.median()),
        "median_y_break": float(events.y_break_clip.median()),
        "median_y_at_t5": float(events.y_at_t5.median()),
        "median_x_disp_t5": float(events.x_disp_t5.median()),
        "share_t5_before_break": float(events.t5_before_break.mean()),
        "share_straight_at_t5": float(events.straight_at_t5.mean()),
        "median_break_minus_t5": float((events.y_break_clip - events.t5_clip).median()),
        "n": int(len(board)),
        "t5_vs_break": pair(board, "t5_clip", "y_break_clip"),
        "break_reliability": reliability(events, "y_break_clip"),
        "burst_reliability": reliability(events, "post_break_burst"),
        "t5_reliability": reliability(events, "t5_clip"),
        "break_epa": pair(board, "y_break_clip", "coverage_epa"),
        "burst_epa": pair(board, "post_break_burst", "coverage_epa"),
        "break_forty": pair(board, "y_break_clip", "forty"),
        "years_break_epa": {str(int(y)): pair(g, "y_break_clip", "coverage_epa", min_n=6) for y, g in board.groupby("draft_year")},
        "years_burst_epa": {str(int(y)): pair(g, "post_break_burst", "coverage_epa", min_n=6) for y, g in board.groupby("draft_year")},
        "break_increment": residual(board, "y_break_clip", "coverage_epa", ["forty", "combine_weight", "combine_height", "draft_pick"]),
        "burst_increment": residual(board, "post_break_burst", "coverage_epa", ["forty", "combine_weight", "combine_height", "draft_pick"]),
        "season_break_epa": {
            f"{int(d)}_{int(s)}": pair(g, "y_break_clip", "coverage_epa", min_n=6)
            for (d, s), g in season.groupby(["draft_year", "season"])
        },
        "season_burst_epa": {
            f"{int(d)}_{int(s)}": pair(g, "post_break_burst", "coverage_epa", min_n=6)
            for (d, s), g in season.groupby(["draft_year", "season"])
        },
        "note": "Companion clocks are geometry-locked. The locked primary remains clip-start time-to-5.",
    }
    with open(OUT / "cb_45_football_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
