"""Validate pre-specified WR comeback/curl break features."""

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
from importlib.machinery import SourceFileLoader

skill = SourceFileLoader("skill16", str(ROOT / "scripts" / "16_prespecified_skill.py")).load_module()

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=10):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual(df, feat, y, controls):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < 15:
        return {"n": int(len(use)), "rho": None, "p": None}
    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid
    rx = resid(use[feat], use[controls])
    ry = resid(use[y], use[controls])
    rho, p = spearmanr(rx, ry)
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def attempt_reliability(tracking, drill, fn, feat):
    rows = []
    sub = tracking[tracking.drill_name == drill]
    recs = []
    for event_id, g in sub.groupby("event_id", sort=False):
        f = fn(g)
        f["nfl_id"] = int(g.nfl_id.iloc[0])
        f["attempt"] = int(g.attempt.iloc[0])
        recs.append(f)
    ev = pd.DataFrame(recs)
    for nfl_id, g in ev.groupby("nfl_id"):
        if g.attempt.nunique() >= 2 and g[feat].notna().sum() >= 2:
            gg = g.sort_values("attempt")
            rows.append({"a1": gg.iloc[0][feat], "a2": gg.iloc[1][feat]})
    rel = pd.DataFrame(rows)
    if len(rel) < 10:
        return {"n": int(len(rel)), "rho": None, "p": None, "attempts_per_player": ev.groupby("nfl_id").size().value_counts().to_dict()}
    rho, p = spearmanr(rel.a1, rel.a2)
    return {
        "n": int(len(rel)),
        "rho": float(rho),
        "p": float(p),
        "attempts_per_player": {str(k): int(v) for k, v in ev.groupby("nfl_id").size().value_counts().to_dict().items()},
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    base = left.merge(outcomes.drop(columns=[c for c in outcomes.columns if c in left.columns and c != "nfl_id"]), on="nfl_id")
    base["draft_pick"] = num(base["draft_overall_pick"]).fillna(270)
    controls = ["forty", "combine_weight", "combine_height", "draft_pick"]

    curl = skill.extract(tracking, "CURL_ROUTE_RIGHT", skill.wr_break_features).add_prefix("curl_").rename(columns={"curl_nfl_id": "nfl_id"})
    comeback = skill.extract(tracking, "COMEBACK_ROUTE_RIGHT", skill.wr_break_features).add_prefix("cb_").rename(columns={"cb_nfl_id": "nfl_id"})
    wr = base[base.combine_position == "WR"].merge(curl, on="nfl_id", how="left").merge(comeback, on="nfl_id", how="left")
    wr20 = wr[wr.targets.fillna(0) >= 20].copy()
    wr_break = wr[wr.break_targets.fillna(0) >= 12].copy()

    report = {
        "reliability": {
            "comeback_brake": attempt_reliability(tracking, "COMEBACK_ROUTE_RIGHT", skill.wr_break_features, "brake_peak"),
            "curl_speed_drop": attempt_reliability(tracking, "CURL_ROUTE_RIGHT", skill.wr_break_features, "speed_drop"),
            "curl_brake": attempt_reliability(tracking, "CURL_ROUTE_RIGHT", skill.wr_break_features, "brake_peak"),
        },
        "links": {
            "cb_brake_vs_break_sep": pair(wr_break, "cb_brake_peak", "break_mean_sep"),
            "cb_brake_vs_forty": pair(wr_break, "cb_brake_peak", "forty"),
            "curl_drop_vs_break_sep": pair(wr_break, "curl_speed_drop", "break_mean_sep"),
            "curl_drop_vs_forty": pair(wr_break, "curl_speed_drop", "forty"),
            "curl_brake_vs_break_sep": pair(wr_break, "curl_brake_peak", "break_mean_sep"),
            "forty_vs_break_sep": pair(wr_break, "forty", "break_mean_sep"),
        },
        "increment": {
            "cb_brake_break_sep": residual(wr_break, "cb_brake_peak", "break_mean_sep", controls),
            "curl_drop_break_sep": residual(wr_break, "curl_speed_drop", "break_mean_sep", controls),
            "curl_brake_break_sep": residual(wr_break, "curl_brake_peak", "break_mean_sep", controls),
        },
        "years": {},
        "holdout": {},
    }
    for year, g in wr_break.groupby("draft_year"):
        report["years"][str(int(year))] = {
            "cb_brake_break_sep": pair(g, "cb_brake_peak", "break_mean_sep", min_n=8),
            "curl_drop_break_sep": pair(g, "curl_speed_drop", "break_mean_sep", min_n=8),
        }
    te = wr_break[wr_break.draft_year == 2025]
    report["holdout"] = {
        "cb_brake_break_sep": pair(te, "cb_brake_peak", "break_mean_sep", min_n=8),
        "curl_drop_break_sep": pair(te, "curl_speed_drop", "break_mean_sep", min_n=8),
        "cb_brake_mean_sep": pair(wr20[wr20.draft_year == 2025], "cb_brake_peak", "mean_sep", min_n=8),
    }

    board = wr_break[
        ["display_name", "draft_year", "targets", "break_targets", "cb_brake_peak", "curl_speed_drop", "forty", "break_mean_sep", "mean_sep", "catch_rate"]
    ].sort_values("break_mean_sep", ascending=False)
    board.to_csv(OUT / "wr_break_players.csv", index=False)
    with open(OUT / "wr_break_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(board.head(12).to_string(index=False))
    print("--- low sep ---")
    print(board.tail(8).to_string(index=False))


if __name__ == "__main__":
    main()
