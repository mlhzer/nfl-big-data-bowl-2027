"""Fold-pull clocks vs OL pass-block outcomes. Pull is a run-game drill."""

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
OL_POS = {"T", "G", "C"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER") & (tracking.drill_name == "OL_PULL_DRILL_FOLD_BLOCK_RIGHT")
    ]
    rows = []
    for event_id, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        x = d.x.to_numpy(float)
        y = d.y.to_numpy(float)
        onset = 0
        hit = np.where(s >= 1.0)[0]
        if hit.size:
            onset = int(hit[0])
        end = min(onset + 10, len(s) - 1)
        t5 = np.where(s[onset:] >= 5.0)[0]
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "draft_year": int(d.draft_year.iloc[0]),
                "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])),
                "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
                "peak_speed": float(np.nanmax(s)),
                "duration_s": (len(s) - 1) * 0.1,
            }
        )
    feat = pd.DataFrame(rows)
    players = pd.read_parquet(PROC / "players.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    base = feat.merge(players[["nfl_id", "nfl_position"]], on="nfl_id")
    base = base.merge(outcomes[["nfl_id", "pass_block_snaps", "sack_rate", "pressure_rate"]], on="nfl_id", how="left")
    base = base.merge(combine[["nfl_id", "forty"]], on="nfl_id", how="left")
    ol = base[base.nfl_position.isin(OL_POS) & (base.pass_block_snaps.fillna(0) >= 40)].copy()

    report = {
        "n_players": int(len(feat)),
        "n_ol40": int(len(ol)),
        "reached_5": float(feat.time_to_5.notna().mean()),
        "median_time_to_5": float(feat.time_to_5.median()),
        "links": {},
        "years": {},
        "holdout_2025": {},
        "guards": {},
    }
    for clock in ["disp_1s", "time_to_5", "peak_speed"]:
        report["links"][clock] = {
            "sack": pair(ol, clock, "sack_rate"),
            "pressure": pair(ol, clock, "pressure_rate"),
            "forty": pair(ol, clock, "forty"),
        }
        report["years"][clock] = {
            str(int(y)): {"sack": pair(g, clock, "sack_rate", min_n=6), "pressure": pair(g, clock, "pressure_rate", min_n=6)}
            for y, g in ol.groupby("draft_year")
        }
        te = ol[ol.draft_year == 2025]
        report["holdout_2025"][clock] = {"sack": pair(te, clock, "sack_rate", min_n=6), "pressure": pair(te, clock, "pressure_rate", min_n=6)}
        g = ol[ol.nfl_position == "G"]
        report["guards"][clock] = {"sack": pair(g, clock, "sack_rate"), "pressure": pair(g, clock, "pressure_rate")}

    with open(OUT / "ol_fold_pull_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
