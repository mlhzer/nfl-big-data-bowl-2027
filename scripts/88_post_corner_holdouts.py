"""Holdout checks for locked post-corner time-to-5.

Primary clock is onset-aligned time-to-5, locked from structure: every event
reaches 5 yd/s before the heading-change break. Break time is a companion
and is not swapped in after seeing outcomes.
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


def heading(dx, dy):
    return float(np.arctan2(dy, dx))


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    x = num(d.x).to_numpy(float)
    y = num(d.y).to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    j = min(onset + 10, len(d) - 1)
    dx = float(x[j] - x[onset])
    dy = float(y[j] - y[onset])
    stem_h = heading(dx, dy) if (dx or dy) else 0.0
    brk = np.nan
    for i in range(onset + 10, max(onset + 10, len(d) - 5)):
        h = heading(float(x[i + 5] - x[i]), float(y[i + 5] - y[i]))
        dang = abs((h - stem_h + np.pi) % (2 * np.pi) - np.pi)
        if dang >= np.deg2rad(25):
            brk = 0.1 * (i - onset)
            break
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "attempt": int(d.attempt.iloc[0]),
        "t5": float(t5[0] * 0.1) if t5.size else np.nan,
        "break_s": brk,
        "speed_2s": float(s[min(onset + 20, len(s) - 1)]),
    }


def player_mean(events: pd.DataFrame, col: str) -> pd.DataFrame:
    return events.groupby("nfl_id")[col].mean().reset_index()


def reliability(events: pd.DataFrame, col: str) -> dict:
    rows = []
    for _, g in events.groupby("nfl_id"):
        if g.attempt.nunique() >= 2 and g[col].notna().sum() >= 2:
            gg = g.sort_values("attempt")
            rows.append({"a1": gg.iloc[0][col], "a2": gg.iloc[1][col]})
    rel = pd.DataFrame(rows)
    return pair(rel, "a1", "a2", min_n=8) if len(rel) else {"n": 0, "rho": None, "p": None}


def leave_one(df, a, b) -> dict:
    d = df[[a, b, "nfl_id"]].dropna()
    if len(d) < 10:
        return {"n": int(len(d)), "min": None, "max": None}
    rhos = []
    for nfl_id in d.nfl_id:
        sub = d[d.nfl_id != nfl_id]
        rho, _ = spearmanr(sub[a], sub[b])
        rhos.append(float(rho))
    return {"n": int(len(d)), "min": min(rhos), "max": max(rhos)}


def drill_events(tracking: pd.DataFrame, drill: str) -> pd.DataFrame:
    rows = [clocks(g) for _, g in tracking[tracking.drill_name == drill].groupby("event_id")]
    return pd.DataFrame(rows)


def board_report(wr: pd.DataFrame, feat: str) -> dict:
    years = {str(int(y)): pair(g, feat, "mean_sep") for y, g in wr.groupby("draft_year")}
    return {
        "t5_sep": pair(wr, feat, "mean_sep"),
        "t5_catch": pair(wr, feat, "catch_rate"),
        "t5_forty": pair(wr, feat, "forty"),
        "residual_sep": residual(wr, feat, "mean_sep", ["forty", "combine_weight", "combine_height", "draft_pick"]),
        "years_sep": years,
        "leave_one_sep": leave_one(wr, feat, "mean_sep"),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER")].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    base = left.merge(outcomes.drop(columns=[c for c in outcomes.columns if c in left.columns and c != "nfl_id"]), on="nfl_id")
    base["draft_pick"] = num(base["draft_overall_pick"]).fillna(270)
    wr = base[(base.combine_position == "WR") & (base.targets.fillna(0) >= 20)].copy()

    report = {"wr20_n": int(len(wr))}
    for drill, key in (
        ("POST_CORNER_ROUTE_RIGHT", "right"),
        ("POST_CORNER_ROUTE_LEFT", "left"),
    ):
        events = drill_events(tracking, drill)
        feat = player_mean(events, "t5").rename(columns={"t5": f"{key}_t5"})
        br = player_mean(events, "break_s").rename(columns={"break_s": f"{key}_break"})
        board = wr.merge(feat, on="nfl_id", how="left").merge(br, on="nfl_id", how="left")
        report[key] = {
            "events": int(len(events)),
            "players": int(events.nfl_id.nunique()),
            "t5_reliability": reliability(events, "t5"),
            "break_reliability": reliability(events, "break_s"),
            "board_n": int(board[f"{key}_t5"].notna().sum()),
            "primary": board_report(board, f"{key}_t5"),
            "companion_break_sep": pair(board, f"{key}_break", "mean_sep"),
            "t5_vs_break": pair(board, f"{key}_t5", f"{key}_break"),
        }
        # 2025 right stem heading differs. Report that year split without recutting the clock.
        if key == "right":
            y2025 = board[board.draft_year == 2025]
            report[key]["right_2025_sep"] = pair(y2025, f"{key}_t5", "mean_sep")

    OUT.mkdir(exist_ok=True)
    (OUT / "post_corner_holdouts.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
