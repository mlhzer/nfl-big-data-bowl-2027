"""Remaining WR, TE, DB, and DL skill-drill holdouts with clocks locked from structure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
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


def peak_clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    return {
        "peak": float(np.nanmax(s)),
        "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
        "nfl_id": int(d.nfl_id.iloc[0]),
    }


def extract_peak(tracking, drill, drill_type=None):
    sub = tracking[tracking.drill_name == drill]
    if drill_type is not None:
        sub = sub[sub.drill_type == drill_type]
    events = pd.DataFrame([peak_clocks(g) for _, g in sub.groupby("event_id")])
    player = events.groupby("nfl_id")[["peak", "time_to_5"]].mean().reset_index()
    rel = []
    for _, g in events.sort_values("attempt").groupby("nfl_id"):
        if len(g) >= 2:
            rel.append({"a": float(g.peak.iloc[0]), "b": float(g.peak.iloc[1])})
    return events, player, pair(pd.DataFrame(rel), "a", "b") if rel else {"n": 0, "rho": None, "p": None}


def year_links(board, feat, y):
    return {str(int(year)): pair(g, feat, y, min_n=6) for year, g in board.groupby("draft_year")}


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"]
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    report = {}

    wr = outcomes[outcomes.combine_position == "WR"]
    wr20 = wr[wr.targets.fillna(0) >= 20]
    _, gauntlet, gauntlet_rel = extract_peak(tracking, "GAUNTLET_DRILL", "SKILL_DRILLS_WR")
    wr_g = wr20.merge(gauntlet, on="nfl_id", how="inner")
    report["wr_gauntlet"] = {
        "n": int(len(wr_g)),
        "peak_sep": pair(wr_g, "peak", "mean_sep"),
        "peak_catch": pair(wr_g, "peak", "catch_rate"),
        "peak_forty": pair(wr_g, "peak", "forty"),
        "attempt_reliability": gauntlet_rel,
        "years_sep": year_links(wr_g, "peak", "mean_sep"),
    }
    _, over, _ = extract_peak(tracking, "OVER_SHOULDER_ADJUST", "SKILL_DRILLS_WR")
    wr_o = wr20.merge(over, on="nfl_id", how="inner")
    report["wr_over_shoulder"] = {
        "n": int(len(wr_o)),
        "peak_sep": pair(wr_o, "peak", "mean_sep"),
        "peak_catch": pair(wr_o, "peak", "catch_rate"),
        "peak_forty": pair(wr_o, "peak", "forty"),
        "years_sep": year_links(wr_o, "peak", "mean_sep"),
    }

    te = outcomes[outcomes.combine_position == "TE"]
    te20 = te[te.targets.fillna(0) >= 20]
    hook = skill.extract(tracking[tracking.drill_type == "SKILL_DRILLS_TE"], "HOOK_ROUTE_RIGHT", skill.wr_break_features)
    te_h = te20.merge(hook, on="nfl_id", how="inner")
    report["te_hook"] = {
        "n": int(len(te_h)),
        "median_speed_drop": float(te_h.speed_drop.median()) if len(te_h) else None,
        "drop_sep": pair(te_h, "speed_drop", "mean_sep"),
        "drop_catch": pair(te_h, "speed_drop", "catch_rate"),
        "years_sep": year_links(te_h, "speed_drop", "mean_sep"),
    }
    for drill in ["CORNER_ROUTE", "WHEEL_ROUTE_LEFT"]:
        _, player, _ = extract_peak(tracking, drill, "SKILL_DRILLS_TE")
        board = te20.merge(player, on="nfl_id", how="inner")
        report[f"te_{drill.lower()}"] = {
            "n": int(len(board)),
            "peak_sep": pair(board, "peak", "mean_sep"),
            "peak_forty": pair(board, "peak", "forty"),
            "years_sep": year_links(board, "peak", "mean_sep"),
        }

    _, db_g, db_rel = extract_peak(tracking, "GAUNTLET_DRILL", "SKILL_DRILLS_DB")
    cb_g = cb.merge(db_g, on="nfl_id", how="inner")
    report["db_gauntlet"] = {
        "n": int(len(cb_g)),
        "peak_epa": pair(cb_g, "peak", "coverage_epa"),
        "t5_epa": pair(cb_g, "time_to_5", "coverage_epa"),
        "peak_forty": pair(cb_g, "peak", "forty"),
        "attempt_reliability": db_rel,
        "years_epa": year_links(cb_g, "peak", "coverage_epa"),
    }

    dl = outcomes[(outcomes.combine_position == "DL") & (outcomes.rush_snaps.fillna(0) >= 40)]
    _, pedal, _ = extract_peak(tracking, "BACK_PEDAL_AND_REACT", "SKILL_DRILLS_DL")
    dl_p = dl.merge(pedal, on="nfl_id", how="inner")
    report["dl_back_pedal"] = {
        "n": int(len(dl_p)),
        "t5_get_off": pair(dl_p, "time_to_5", "mean_get_off"),
        "peak_pressure": pair(dl_p, "peak", "pressure_rate_def"),
        "peak_forty": pair(dl_p, "peak", "forty"),
        "years_t5_get_off": year_links(dl_p, "time_to_5", "mean_get_off"),
    }

    with open(OUT / "remaining_skill_drills_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
