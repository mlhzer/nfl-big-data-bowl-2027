"""Named-player sense check for the unfrozen CB 90-degree clock."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DRILL = "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    rows = []
    for _, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        onset = 0
        hit = np.where(s >= 1.0)[0]
        if hit.size:
            onset = int(hit[0])
        t5 = np.where(s[onset:] >= 5.0)[0]
        rows.append({"nfl_id": int(d.nfl_id.iloc[0]), "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan})
    player = pd.DataFrame(rows).groupby("nfl_id").time_to_5.mean().reset_index()
    cb = pd.read_csv(OUT / "cb_transition_players.csv").merge(player, on="nfl_id", how="left")
    board = cb.dropna(subset=["time_to_5", "coverage_epa"]).copy()
    slow = board.sort_values("time_to_5", ascending=False)
    fast = board.sort_values("time_to_5", ascending=True)
    best = board.sort_values("coverage_epa", ascending=True)
    worst = board.sort_values("coverage_epa", ascending=False)
    cols = ["display_name", "draft_year", "time_to_5", "coverage_epa", "completion_allowed", "cov_pass_snaps"]
    report = {
        "n": int(len(board)),
        "slowest_clock": slow[cols].head(5).to_dict(orient="records"),
        "fastest_clock": fast[cols].head(5).to_dict(orient="records"),
        "best_epa": best[cols].head(5).to_dict(orient="records"),
        "worst_epa": worst[cols].head(5).to_dict(orient="records"),
        "slow_half_mean_epa": float(board.loc[board.time_to_5 >= board.time_to_5.median(), "coverage_epa"].mean()),
        "fast_half_mean_epa": float(board.loc[board.time_to_5 < board.time_to_5.median(), "coverage_epa"].mean()),
    }
    with open(OUT / "cb_90_named_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
