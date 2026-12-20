"""Football-sense and holdout audit of DL BACK_PEDAL_AND_REACT.

Locked from traces before outcomes: is onset time-to-5 a stem clock or a break
clock? The y-break is the first frame after onset where |y| moves 1.0 yard from
the median y of the first 1.5 s after onset. Do not switch clocks after seeing
outcomes.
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
DRILL = "BACK_PEDAL_AND_REACT"
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}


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
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    post_s = s[onset:]
    post_x = x[onset:]
    post_y = y[onset:]
    t5 = np.where(post_s >= 5.0)[0]
    t5i = int(t5[0]) if t5.size else None
    stem_y = float(np.nanmedian(post_y[: min(len(post_y), 16)]))
    ybrk = np.where(np.abs(post_y - stem_y) >= 1.0)[0]
    bri = int(ybrk[0]) if ybrk.size else None
    end = min(10, len(post_x) - 1)
    burst = np.nan
    if bri is not None and bri + 10 < len(post_x):
        burst = float(np.hypot(post_x[bri + 10] - post_x[bri], post_y[bri + 10] - post_y[bri]))
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
        "t5": float(t5i * 0.1) if t5i is not None else np.nan,
        "break_s": float(bri * 0.1) if bri is not None else np.nan,
        "disp_1s": float(np.hypot(post_x[end] - post_x[0], post_y[end] - post_y[0])),
        "y_at_t5": float(abs(post_y[t5i] - stem_y)) if t5i is not None else np.nan,
        "t5_after_break": bool(t5i is not None and bri is not None and t5i >= bri),
        "straight_at_t5": bool(t5i is not None and abs(post_y[t5i] - stem_y) < 1.0),
        "post_break_burst": burst,
        "found": bool(ybrk.size),
    }


def reliability(events, col):
    rel = []
    for _, g in events.sort_values("attempt").groupby("nfl_id"):
        if g[col].notna().sum() >= 2:
            rel.append({"a": float(g[col].iloc[0]), "b": float(g[col].iloc[1])})
    return pair(pd.DataFrame(rel), "a", "b") if rel else {"n": 0, "rho": None, "p": None}


def season_outcomes() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    rush = plays[
        (plays.season_type == "REG")
        & plays.player_get_off.notna()
        & plays.lined_up_position.astype(str).isin(DL_POS)
    ].copy()
    rush["get_off"] = num(rush.player_get_off)
    rush["pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    season = rush.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"),
        get_off=("get_off", "mean"),
        pressure=("pressure", "mean"),
    ).reset_index()
    return season[season.snaps >= 40]


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_name == DRILL)
        & (tracking.drill_type == "SKILL_DRILLS_DL")
    ]
    events = pd.DataFrame([clocks(g) for _, g in tracking.groupby("event_id")])
    player = events.groupby("nfl_id")[["t5", "break_s", "disp_1s", "post_break_burst"]].mean().reset_index()
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    board = outcomes.merge(player, on="nfl_id", how="inner")
    board["draft_pick"] = num(board.draft_overall_pick).fillna(270)
    board = board[(board.combine_position == "DL") & (board.rush_snaps.fillna(0) >= 40)].copy()
    edge = board[board.nfl_position.isin(["DE", "OLB"])]
    interior = board[~board.nfl_position.isin(["DE", "OLB"])]
    season = season_outcomes().merge(board[["nfl_id", "draft_year", "t5", "break_s", "disp_1s"]], on="nfl_id")

    report = {
        "n_events": int(len(events)),
        "found_share": float(events.found.mean()),
        "share_t5_after_break": float(events.t5_after_break.mean()),
        "share_straight_at_t5": float(events.straight_at_t5.mean()),
        "median_t5": float(events.t5.median()),
        "median_break": float(events.break_s.median()),
        "median_y_at_t5": float(events.y_at_t5.median()),
        "n": int(len(board)),
        "t5_reliability": reliability(events, "t5"),
        "break_reliability": reliability(events, "break_s"),
        "disp_reliability": reliability(events, "disp_1s"),
        "t5_get_off": pair(board, "t5", "mean_get_off"),
        "t5_pressure": pair(board, "t5", "pressure_rate_def"),
        "break_get_off": pair(board, "break_s", "mean_get_off"),
        "break_pressure": pair(board, "break_s", "pressure_rate_def"),
        "disp_get_off": pair(board, "disp_1s", "mean_get_off"),
        "disp_pressure": pair(board, "disp_1s", "pressure_rate_def"),
        "burst_pressure": pair(board, "post_break_burst", "pressure_rate_def"),
        "t5_forty": pair(board, "t5", "forty"),
        "disp_forty": pair(board, "disp_1s", "forty"),
        "years_disp_get_off": {str(int(y)): pair(g, "disp_1s", "mean_get_off", min_n=6) for y, g in board.groupby("draft_year")},
        "years_disp_pressure": {str(int(y)): pair(g, "disp_1s", "pressure_rate_def", min_n=6) for y, g in board.groupby("draft_year")},
        "years_break_get_off": {str(int(y)): pair(g, "break_s", "mean_get_off", min_n=6) for y, g in board.groupby("draft_year")},
        "edge_disp_get_off": pair(edge, "disp_1s", "mean_get_off"),
        "interior_disp_get_off": pair(interior, "disp_1s", "mean_get_off"),
        "disp_get_off_increment": residual(board, "disp_1s", "mean_get_off", ["forty", "combine_weight", "combine_height", "draft_pick"]),
        "disp_pressure_increment": residual(board, "disp_1s", "pressure_rate_def", ["forty", "combine_weight", "combine_height", "draft_pick"]),
        "season_disp_get_off": {
            f"{int(d)}_{int(s)}": pair(g, "disp_1s", "get_off", min_n=6)
            for (d, s), g in season.groupby(["draft_year", "season"])
        },
        "season_disp_pressure": {
            f"{int(d)}_{int(s)}": pair(g, "disp_1s", "pressure", min_n=6)
            for (d, s), g in season.groupby(["draft_year", "season"])
        },
        "note": "Companion clocks are geometry-locked. Previous time-to-5 vs get-off screen stays the reference miss.",
    }
    with open(OUT / "dl_back_pedal_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
