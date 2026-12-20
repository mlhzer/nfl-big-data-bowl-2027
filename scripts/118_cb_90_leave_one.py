"""Career leave-one-player check for the locked CB 90-degree time-to-5 clock.

Coverage EPA stays the primary. Do not switch clocks after seeing this check.
"""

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
DRILL = "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def onset_time_to_5(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    return float(t5[0] * 0.1) if t5.size else np.nan


def leave_one(df, a, b) -> dict:
    d = df[[a, b, "nfl_id", "display_name"]].dropna()
    rows = []
    for nfl_id, name in zip(d.nfl_id, d.display_name):
        sub = d[d.nfl_id != nfl_id]
        rho, _ = spearmanr(sub[a], sub[b])
        rows.append((float(rho), int(nfl_id), str(name)))
    rhos = [r[0] for r in rows]
    weakest = max(rows, key=lambda x: x[0])
    strongest = min(rows, key=lambda x: x[0])
    return {
        "n": int(len(d)),
        "min": min(rhos),
        "max": max(rhos),
        "drop_weakest_name": weakest[2],
        "drop_strongest_name": strongest[2],
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_name.eq(DRILL)].copy()
    locked = pd.read_csv(OUT / "cb_transition_players.csv")
    rows = []
    for _, g in tracking.groupby("event_id"):
        rows.append({"nfl_id": int(g.nfl_id.iloc[0]), "t90": onset_time_to_5(g)})
    feats = pd.DataFrame(rows).groupby("nfl_id").t90.mean().reset_index()
    cb40 = locked.merge(feats, on="nfl_id", how="left")
    cb40 = cb40[cb40.cov_pass_snaps.fillna(0) >= 40].copy()
    report = {
        "n": int(len(cb40)),
        "t90_epa": pair(cb40, "t90", "coverage_epa"),
        "leave_one_epa": leave_one(cb40, "t90", "coverage_epa"),
        "years_leave_one": {
            str(int(y)): leave_one(g, "t90", "coverage_epa") for y, g in cb40.groupby("draft_year")
        },
        "years_epa": {str(int(y)): pair(g, "t90", "coverage_epa", min_n=6) for y, g in cb40.groupby("draft_year")},
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
