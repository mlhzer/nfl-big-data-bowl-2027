"""Translate CB Combine pedal speed to Sunday coverage movement."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DB_POS = {"CB", "SLOT_CB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=10):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"]
    cov = reg[
        reg.lined_up_position.astype(str).isin(DB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ]
    merged = kin.merge(cov[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
    sunday = merged.groupby("nfl_id").agg(
        sunday_cov_plays=("play_id", "size"),
        sunday_cov_disp_1s=("disp_1s", "mean"),
        sunday_cov_peak_1s=("peak_speed_1s", "mean"),
        sunday_cov_burst=("burst_1s", "mean"),
        sunday_cov_peak=("peak_speed", "mean"),
    ).reset_index()

    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    # rebuild pedal speeds
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION")
    ]
    rows = []
    for _, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        t = pd.Series(range(len(s))) * 0.1
        rows.append({"nfl_id": int(d.nfl_id.iloc[0]), "speed_2_0": float(np_interp(t, s, 2.0))})
    pedal = pd.DataFrame(rows).groupby("nfl_id").mean().reset_index()
    cb = cb.merge(pedal, on="nfl_id", how="left").merge(sunday, on="nfl_id", how="left")

    report = {
        "n": int(len(cb)),
        "combine_speed_vs_sunday_disp": pair(cb, "speed_2_0", "sunday_cov_disp_1s"),
        "combine_speed_vs_sunday_peak1": pair(cb, "speed_2_0", "sunday_cov_peak_1s"),
        "combine_t5_vs_sunday_disp": pair(cb, "time_to_5yds", "sunday_cov_disp_1s"),
        "sunday_disp_vs_epa": pair(cb, "sunday_cov_disp_1s", "coverage_epa"),
        "sunday_peak1_vs_epa": pair(cb, "sunday_cov_peak_1s", "coverage_epa"),
        "years": {},
    }
    for year, g in cb.groupby("draft_year"):
        report["years"][str(int(year))] = {
            "combine_speed_sunday_disp": pair(g, "speed_2_0", "sunday_cov_disp_1s", min_n=6),
            "t5_epa": pair(g, "time_to_5yds", "coverage_epa", min_n=6),
            "median_t5": float(g.time_to_5yds.median()),
            "median_epa": float(g.coverage_epa.median()),
        }
    with open(OUT / "cb_sunday_translation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def np_interp(t, s, sec):
    import numpy as np

    t = np.asarray(t, dtype=float)
    s = np.asarray(s, dtype=float)
    if t[-1] < sec:
        return np.nan
    return float(np.interp(sec, t, s))


if __name__ == "__main__":
    main()
