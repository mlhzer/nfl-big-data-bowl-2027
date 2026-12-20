"""2025 OL wave clip check and richer DB coverage outcomes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=10):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def db_coverage_outcomes() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    cov = reg[
        reg.lined_up_position.astype(str).isin(DB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ].copy()
    cov["complete"] = cov.pass_result.astype(str).eq("C").astype(float)
    cov["epa"] = num(cov["expected_points_added"])
    cov["yards"] = num(cov["yards_gained"])
    cov["man"] = cov.coverage_assignment.astype(str).eq("MAN")
    player = cov.groupby("nfl_id").agg(
        cov_pass_snaps=("play_id", "size"),
        completion_allowed=("complete", "mean"),
        coverage_epa=("epa", "mean"),
        coverage_yards=("yards", "mean"),
        man_share=("man", "mean"),
    )
    man = cov[cov.man].groupby("nfl_id").agg(
        man_snaps=("play_id", "size"),
        man_completion_allowed=("complete", "mean"),
        man_epa=("epa", "mean"),
    )
    return player.join(man, how="left").reset_index()


def main() -> None:
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    ol = wave.merge(outcomes.drop(columns=["draft_year"]), on="nfl_id", how="left")
    ol40 = ol[ol.pass_block_snaps.fillna(0) >= 40].copy()

    report = {
        "wave_year_clip": {},
        "wave_2025": {},
        "db": {},
    }
    for year, g in ol.groupby("draft_year"):
        report["wave_year_clip"][str(int(year))] = {
            "n": int(len(g)),
            "median_duration_s": float(g.duration_s.median()),
            "median_burst": float(g.burst_1s.median()),
            "median_burst_start_speed": float(g.burst_speed_at_start.median()),
            "burst_before_finish": float((g.burst_start_s < g.finish_onset_s - 0.5).mean()),
        }
    y2025 = ol40[ol40.draft_year == 2025]
    report["wave_2025"] = {
        "ol40_burst_sack": pair(y2025, "burst_1s", "sack_rate"),
        "ol40_burst_pressure": pair(y2025, "burst_1s", "pressure_rate"),
        "ol40_finish_sack": pair(y2025, "finish_peak", "sack_rate"),
        "tackle_burst_sack": pair(y2025[y2025.nfl_position == "T"], "burst_1s", "sack_rate", min_n=8),
    }

    db_out = db_coverage_outcomes()
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    db = players.merge(combine, on=["nfl_id", "draft_year"], how="left").merge(db_out, on="nfl_id", how="left")
    db = db[(db.combine_position == "DB") & (db.cov_pass_snaps.fillna(0) >= 40)].copy()

    drills = {
        "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION": ["peak_speed", "burst_1s", "time_to_5yds"],
        "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL": ["peak_speed", "burst_1s", "time_to_5yds"],
        "BOX_DRILL": ["peak_speed", "burst_1s", "path_efficiency"],
        "W_DRILL": ["peak_speed", "burst_1s", "path_efficiency"],
    }
    rows = []
    for drill, feats in drills.items():
        agg = events[events.drill_name == drill].groupby("nfl_id")[feats].mean().reset_index()
        merged = db.merge(agg, on="nfl_id", how="inner")
        for feat in feats:
            for outcome in ["completion_allowed", "coverage_epa", "man_completion_allowed", "coverage_yards"]:
                rec = pair(merged, feat, outcome)
                rec.update({"drill": drill, "feature": feat, "outcome": outcome})
                te = merged[merged.draft_year == 2025]
                rec["holdout_2025"] = pair(te, feat, outcome, min_n=8)
                rec["vs_forty"] = pair(merged, feat, "forty")
                rows.append(rec)
    rows = sorted([r for r in rows if r["p"] is not None], key=lambda r: r["p"])
    report["db"] = {
        "n": int(len(db)),
        "outcome_describe": db[["completion_allowed", "coverage_epa", "man_completion_allowed"]].describe().to_dict(),
        "top": rows[:20],
    }
    db_out.to_csv(OUT / "db_coverage_players.csv", index=False)
    with open(OUT / "wave_year_db_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"wave_year_clip": report["wave_year_clip"], "wave_2025": report["wave_2025"], "db_n": report["db"]["n"]}, indent=2))
    print("DB top")
    for r in rows[:12]:
        print(r["drill"], r["feature"], r["outcome"], "n", r["n"], "rho", None if r["rho"] is None else round(r["rho"], 3), "p", None if r["p"] is None else round(r["p"], 4), "2025", r["holdout_2025"])


if __name__ == "__main__":
    main()
