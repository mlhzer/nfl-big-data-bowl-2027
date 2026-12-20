"""Remaining unused WR/TE skill-drill holdouts.

Clocks locked from drill structure before outcome links:
- Break routes (TE IN/FLAT, WR POST_CORNER_LEFT, WR SPEED_OUT_LEFT): stem-plant
  speed_drop vs break separation. Time-to-5 is an early get-off on these clips.
- Vertical / catch-adjust (TE END_ZONE_FADE, TE over-shoulder names): peak speed
  vs mean separation, matching the go-route / WR over-shoulder clock.
- 2024 SPEED_OUT_LEFT is the locked analogue of 2023/2025 SPEED_OUT_ROUTE_LEFT.
- 2023 OVER_THE_SHOULDER_ADJUST is the locked analogue of 2024-2025 TE
  OVER_SHOULDER_ADJUST.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402
from importlib.machinery import SourceFileLoader

skill = SourceFileLoader("skill16", str(ROOT / "scripts" / "16_prespecified_skill.py")).load_module()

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


def year_links(board, feat, y, min_n=6):
    return {str(int(year)): pair(g, feat, y, min_n=min_n) for year, g in board.groupby("draft_year")}


def peak_player(tracking, drill, drill_type):
    sub = tracking[(tracking.drill_name == drill) & (tracking.drill_type == drill_type)]
    rows = []
    for _, g in sub.groupby("event_id"):
        d = g.sort_values("time")
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
                "peak": float(d.s.max()),
            }
        )
    events = pd.DataFrame(rows)
    rel = []
    if not events.empty:
        for _, g in events.sort_values("attempt").groupby("nfl_id"):
            if len(g) >= 2:
                rel.append({"a": float(g.peak.iloc[0]), "b": float(g.peak.iloc[1])})
        player = events.groupby("nfl_id").peak.mean().reset_index()
    else:
        player = pd.DataFrame(columns=["nfl_id", "peak"])
    return events, player, pair(pd.DataFrame(rel), "a", "b") if rel else {"n": 0, "rho": None, "p": None}


def extract_break(tracking, drill, drill_type=None):
    sub = tracking[tracking.drill_name == drill]
    if drill_type is not None:
        sub = sub[sub.drill_type == drill_type]
    return skill.extract(sub, drill, skill.wr_break_features)


def break_block(board, feat="speed_drop", y="break_mean_sep"):
    return {
        "n": int(board[[feat, y]].apply(num).dropna().shape[0]),
        "median_speed_drop": float(board.speed_drop.median()) if len(board) and "speed_drop" in board else None,
        "drop_break_sep": pair(board, feat, y),
        "drop_mean_sep": pair(board, feat, "mean_sep"),
        "drop_forty": pair(board, feat, "forty"),
        "years_break_sep": year_links(board, feat, y),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"]
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    report: dict = {"locked_clocks": {}}

    wr = outcomes[outcomes.combine_position == "WR"]
    wr_break = wr[wr.break_targets.fillna(0) >= 12]
    wr_report = {}
    for drill in ["POST_CORNER_ROUTE_LEFT", "SPEED_OUT_LEFT"]:
        feats = extract_break(tracking, drill, "SKILL_DRILLS_WR")
        board = wr_break.merge(feats, on="nfl_id", how="inner")
        wr_report[drill] = break_block(board)
        wr_report[drill]["years_available"] = sorted(
            int(y) for y in tracking.loc[tracking.drill_name == drill, "draft_year"].unique()
        )
    # Combined speed-out family: 2024 SPEED_OUT_LEFT + 2023/2025 SPEED_OUT_ROUTE_LEFT.
    left = extract_break(tracking, "SPEED_OUT_LEFT", "SKILL_DRILLS_WR")
    named = extract_break(tracking, "SPEED_OUT_ROUTE_LEFT", "SKILL_DRILLS_WR")
    family = pd.concat([left, named], ignore_index=True).groupby("nfl_id").mean(numeric_only=True).reset_index()
    wr_report["SPEED_OUT_FAMILY"] = break_block(wr_break.merge(family, on="nfl_id", how="inner"))
    wr_report["SPEED_OUT_FAMILY"]["note"] = "2024 SPEED_OUT_LEFT plus 2023/2025 SPEED_OUT_ROUTE_LEFT"
    report["wr"] = wr_report

    te = outcomes[outcomes.combine_position == "TE"]
    te20 = te[te.targets.fillna(0) >= 20]
    te_break = te[te.break_targets.fillna(0) >= 12]
    te_report = {}
    for drill in ["IN_ROUTE_LEFT", "FLAT_ROUTE_LEFT"]:
        feats = extract_break(tracking, drill, "SKILL_DRILLS_TE")
        board = te_break.merge(feats, on="nfl_id", how="inner")
        te_report[drill] = break_block(board)
        te_report[drill]["n_targets20_drop_sep"] = pair(te20.merge(feats, on="nfl_id"), "speed_drop", "mean_sep")

    _, fade, fade_rel = peak_player(tracking, "END_ZONE_FADE_RIGHT", "SKILL_DRILLS_TE")
    fade_board = te20.merge(fade, on="nfl_id", how="inner")
    te_report["END_ZONE_FADE_RIGHT"] = {
        "n": int(len(fade_board)),
        "peak_sep": pair(fade_board, "peak", "mean_sep"),
        "peak_catch": pair(fade_board, "peak", "catch_rate"),
        "peak_forty": pair(fade_board, "peak", "forty"),
        "attempt_reliability": fade_rel,
        "years_sep": year_links(fade_board, "peak", "mean_sep"),
        "years_available": [2024, 2025],
    }

    _, over_new, _ = peak_player(tracking, "OVER_SHOULDER_ADJUST", "SKILL_DRILLS_TE")
    _, over_old, _ = peak_player(tracking, "OVER_THE_SHOULDER_ADJUST", "SKILL_DRILLS_TE")
    over = pd.concat([over_new, over_old], ignore_index=True).groupby("nfl_id").peak.mean().reset_index()
    over_board = te20.merge(over, on="nfl_id", how="inner")
    te_report["TE_OVER_SHOULDER_FAMILY"] = {
        "n": int(len(over_board)),
        "peak_sep": pair(over_board, "peak", "mean_sep"),
        "peak_catch": pair(over_board, "peak", "catch_rate"),
        "peak_forty": pair(over_board, "peak", "forty"),
        "years_sep": year_links(over_board, "peak", "mean_sep"),
        "note": "2023 OVER_THE_SHOULDER_ADJUST plus 2024-2025 OVER_SHOULDER_ADJUST",
    }
    report["te"] = te_report

    with open(OUT / "remaining_unused_skill_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
