"""Increment and year checks for DB 45-degree transition time-to-5."""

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


def pair(df, a, b, min_n=10):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual(df, feat, y, controls):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < 18:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def main() -> None:
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    db_out = pd.read_csv(OUT / "db_coverage_players.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")

    feat = (
        events[events.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"]
        .groupby("nfl_id")[["time_to_5yds", "peak_speed", "burst_1s"]]
        .mean()
        .reset_index()
    )
    base = players.merge(combine, on=["nfl_id", "draft_year"], how="left").merge(db_out, on="nfl_id", how="left").merge(feat, on="nfl_id", how="inner")
    base = base[(base.combine_position == "DB") & (base.cov_pass_snaps.fillna(0) >= 40)].copy()
    base["draft_pick"] = num(base["draft_overall_pick"]).fillna(270)
    controls = ["forty", "combine_weight", "combine_height", "draft_pick"]

    # Clip audit: when does 5 yd/s happen, and clip length by year.
    tr = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION")]
    clip_rows = []
    for event_id, g in tr.groupby("event_id"):
        s = g.sort_values("time")["s"].to_numpy(float)
        hit = np.where(s >= 5.0)[0]
        clip_rows.append(
            {
                "draft_year": int(g.draft_year.iloc[0]),
                "n_frames": int(len(s)),
                "time_to_5": float(hit[0] * 0.1) if hit.size else np.nan,
                "peak_time": float(np.nanargmax(s) * 0.1),
            }
        )
    clips = pd.DataFrame(clip_rows)

    report = {
        "n": int(len(base)),
        "time_to_5_vs_forty": pair(base, "time_to_5yds", "forty"),
        "time_to_5_vs_epa": pair(base, "time_to_5yds", "coverage_epa"),
        "forty_vs_epa": pair(base, "forty", "coverage_epa"),
        "increment_epa": residual(base, "time_to_5yds", "coverage_epa", controls),
        "increment_man_comp": residual(base, "time_to_5yds", "man_completion_allowed", controls),
        "years": {},
        "clip_year": clips.groupby("draft_year")[["n_frames", "time_to_5", "peak_time"]].median().to_dict(),
        "reached_5_before_3s": float((clips.time_to_5 < 3.0).mean()),
        "median_time_to_5": float(clips.time_to_5.median()),
    }
    for year, g in base.groupby("draft_year"):
        report["years"][str(int(year))] = {
            "epa": pair(g, "time_to_5yds", "coverage_epa", min_n=8),
            "man_comp": pair(g, "time_to_5yds", "man_completion_allowed", min_n=8),
        }

    # Position split: CB vs S
    report["by_pos"] = {}
    for pos, g in base.groupby("nfl_position"):
        report["by_pos"][str(pos)] = pair(g, "time_to_5yds", "coverage_epa", min_n=8)

    with open(OUT / "db_transition_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
