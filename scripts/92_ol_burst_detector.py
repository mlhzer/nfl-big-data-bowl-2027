"""Detector check for the locked OL wave 1-second burst.

Companion windows are 0.8 s and 1.2 s. The primary stays the 1.0 s burst.
Do not switch windows after seeing sack outcomes.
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
WAVE = "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"
WINDOWS = {"burst_08": 8, "burst_10": 10, "burst_12": 12}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def burst(g: pd.DataFrame, frames: int) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    if len(s) <= frames:
        return np.nan
    gain = s[frames:] - s[:-frames]
    return float(np.nanmax(gain)) if np.isfinite(gain).any() else np.nan


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_name.eq(WAVE)].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    rows = []
    for _, g in tracking.groupby("event_id"):
        rec = {"nfl_id": int(g.nfl_id.iloc[0])}
        for name, frames in WINDOWS.items():
            rec[name] = burst(g, frames)
        rows.append(rec)
    feats = pd.DataFrame(rows).groupby("nfl_id").mean(numeric_only=True).reset_index()
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    board = left.merge(outcomes[["nfl_id", "pass_block_snaps", "sack_rate", "pressure_rate"]], on="nfl_id", how="left")
    board = board.merge(feats, on="nfl_id", how="left")
    ol40 = board[(board.combine_position == "OL") & (board.pass_block_snaps.fillna(0) >= 40)].copy()
    report = {"n": int(len(ol40)), "primary": "burst_10"}
    for name in WINDOWS:
        report[name] = {
            "sack": pair(ol40, name, "sack_rate"),
            "pressure": pair(ol40, name, "pressure_rate"),
            "forty": pair(ol40, name, "forty"),
            "years_sack": {str(int(y)): pair(g, name, "sack_rate", min_n=6) for y, g in ol40.groupby("draft_year")},
            "positions_sack": {str(p): pair(g, name, "sack_rate", min_n=8) for p, g in ol40.groupby("nfl_position")},
        }
    report["corr_08_10"] = pair(ol40, "burst_08", "burst_10")
    report["corr_12_10"] = pair(ol40, "burst_12", "burst_10")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
