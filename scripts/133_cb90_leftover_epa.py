"""CB 90-degree leftover coverage EPA after the official forty.

Locked primary stays onset-aligned time-to-5 vs career coverage EPA on the
CB ≥40 board. Leftover EPA is the residual after forty. Do not switch the
primary after seeing leftovers.
"""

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
DRILL = "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def residual_pair(df, feat, y, controls, min_n=15):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < min_n:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def onset_time_to_5(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    return float(t5[0] * 0.1) if t5.size else np.nan


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    rows = []
    for _, g in tracking.groupby("event_id"):
        rows.append({"nfl_id": int(g.nfl_id.iloc[0]), "t90": onset_time_to_5(g)})
    player = pd.DataFrame(rows).groupby("nfl_id").t90.mean().reset_index()
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    board = cb.merge(player, on="nfl_id", how="left")
    complete = board.dropna(subset=["t90", "coverage_epa", "forty"]).copy()
    report = {
        "n_cb40": int(len(board)),
        "n_complete_forty": int(len(complete)),
        "epa_after_forty": residual_pair(complete, "t90", "coverage_epa", ["forty"]),
        "years": {
            str(int(y)): residual_pair(g, "t90", "coverage_epa", ["forty"], min_n=8)
            for y, g in complete.groupby("draft_year")
        },
    }
    (OUT / "cb90_leftover_epa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
