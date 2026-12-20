"""Translate Combine curl throttle to Sunday WR break movement."""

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
BREAK_ROUTES = {"OUT", "IN", "SLANT", "HITCH", "CORNER", "POST", "CROSS", "CURL", "COMEBACK"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=12):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"].copy()
    curl = skill.extract(tracking, "CURL_ROUTE_RIGHT", skill.wr_break_features)
    curl = curl.rename(columns={c: f"curl_{c}" for c in curl.columns if c != "nfl_id"})

    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    rec = reg[
        reg.lined_up_position.astype(str).isin(["WR", "SLOT_WR"])
        & reg.route_ran.astype(str).isin(BREAK_ROUTES)
    ].copy()
    rec["separation_at_pass_forward"] = num(rec["separation_at_pass_forward"])
    merged = kin.merge(
        rec[["game_id", "play_id", "nfl_id", "route_ran", "separation_at_pass_forward"]],
        on=["game_id", "play_id", "nfl_id"],
        how="inner",
    )
    sunday = merged.groupby("nfl_id").agg(
        break_snaps=("play_id", "size"),
        sunday_break_speed_at_pass=("speed_at_pass", "mean"),
        sunday_break_peak_brake=("peak_brake", "mean"),
        sunday_break_sep=("separation_at_pass_forward", "mean"),
        sunday_break_burst=("burst_1s", "mean"),
    ).reset_index()

    wr = outcomes[outcomes.combine_position == "WR"].merge(curl, on="nfl_id", how="left").merge(sunday, on="nfl_id", how="left")
    use = wr[wr.break_targets.fillna(0) >= 12].copy()
    # Year-center curl speed drop so 2025 tracking scale cannot drive the pooled link.
    use["curl_speed_drop_yc"] = use["curl_speed_drop"] - use.groupby("draft_year")["curl_speed_drop"].transform("median")

    report = {
        "n": int(len(use)),
        "sunday_break_snaps_median": float(use.break_snaps.median()) if use.break_snaps.notna().any() else None,
        "links": {
            "curl_drop_vs_break_sep": pair(use, "curl_speed_drop", "break_mean_sep"),
            "curl_drop_yc_vs_break_sep": pair(use, "curl_speed_drop_yc", "break_mean_sep"),
            "curl_drop_vs_sunday_pass_speed": pair(use, "curl_speed_drop", "sunday_break_speed_at_pass"),
            "curl_drop_vs_sunday_brake": pair(use, "curl_speed_drop", "sunday_break_peak_brake"),
            "sunday_brake_vs_break_sep": pair(use, "sunday_break_peak_brake", "break_mean_sep"),
            "sunday_pass_speed_vs_break_sep": pair(use, "sunday_break_speed_at_pass", "break_mean_sep"),
        },
        "years_yc": {},
    }
    for year, g in use.groupby("draft_year"):
        report["years_yc"][str(int(year))] = pair(g, "curl_speed_drop_yc", "break_mean_sep", min_n=8)

    with open(OUT / "wr_sunday_break_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
