"""Test whether CB time-to-5 is pedal control rather than raw burst."""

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


def pair(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 10:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION")
    ]
    rows = []
    for event_id, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        t = np.arange(len(s)) * 0.1
        def speed_at(sec):
            if t[-1] < sec:
                return np.nan
            return float(np.interp(sec, t, s))
        hit = np.where(s >= 5.0)[0]
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "speed_1_0": speed_at(1.0),
                "speed_1_5": speed_at(1.5),
                "speed_2_0": speed_at(2.0),
                "speed_2_5": speed_at(2.5),
                "time_to_5": float(hit[0] * 0.1) if hit.size else np.nan,
                "pedal_peak_3s": float(np.nanmax(s[t <= 3.0])),
            }
        )
    feat = pd.DataFrame(rows).groupby("nfl_id").mean(numeric_only=True).reset_index()
    cb = pd.read_csv(OUT / "cb_transition_players.csv").merge(feat, on="nfl_id", how="left")
    report = {
        "n": int(len(cb)),
        "speed_1_5_vs_epa": pair(cb.speed_1_5, cb.coverage_epa),
        "speed_2_0_vs_epa": pair(cb.speed_2_0, cb.coverage_epa),
        "pedal_peak_vs_epa": pair(cb.pedal_peak_3s, cb.coverage_epa),
        "time_to_5_vs_speed_2_0": pair(cb.time_to_5yds, cb.speed_2_0),
        "years": {},
    }
    for year, g in cb.groupby("draft_year"):
        report["years"][str(int(year))] = {
            "speed_2_0_epa": pair(g.speed_2_0, g.coverage_epa),
            "time_to_5_epa": pair(g.time_to_5yds, g.coverage_epa),
        }
    with open(OUT / "cb_pedal_control_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
