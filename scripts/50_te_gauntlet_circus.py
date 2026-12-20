"""TE gauntlet and 2025 WR circus-route peak-speed holdouts."""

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


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def peak_events(tracking, drill, drill_type):
    sub = tracking[(tracking.drill_name == drill) & (tracking.drill_type == drill_type)]
    rows = []
    for _, g in sub.groupby("event_id"):
        d = g.sort_values("time")
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
                "peak": float(d.s.max()),
            }
        )
    events = pd.DataFrame(rows)
    rel = []
    for _, g in events.sort_values("attempt").groupby("nfl_id"):
        if len(g) >= 2:
            rel.append({"a": float(g.peak.iloc[0]), "b": float(g.peak.iloc[1])})
    player = events.groupby("nfl_id").peak.mean().reset_index()
    return events, player, pair(pd.DataFrame(rel), "a", "b") if rel else {"n": 0, "rho": None, "p": None}


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"]
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")

    te_events, te_player, te_rel = peak_events(tracking, "GAUNTLET_DRILL", "SKILL_DRILLS_TE")
    te = outcomes[outcomes.combine_position == "TE"].merge(te_player, on="nfl_id")
    te20 = te[te.targets.fillna(0) >= 20]
    circus_events, circus_player, circus_rel = peak_events(tracking, "CIRCUS_ROUTE_LEFT", "SKILL_DRILLS_WR")
    wr = outcomes[(outcomes.combine_position == "WR") & (outcomes.targets.fillna(0) >= 20)].merge(circus_player, on="nfl_id")

    report = {
        "te_gauntlet": {
            "n_events": int(len(te_events)),
            "attempt_reliability": te_rel,
            "n": int(len(te20)),
            "peak_sep": pair(te20, "peak", "mean_sep"),
            "peak_catch": pair(te20, "peak", "catch_rate"),
            "peak_forty": pair(te20, "peak", "forty"),
            "years_sep": {str(int(y)): pair(g, "peak", "mean_sep", min_n=6) for y, g in te20.groupby("draft_year")},
        },
        "wr_circus": {
            "n_events": int(len(circus_events)),
            "years_available": [2025],
            "attempt_reliability": circus_rel,
            "n": int(len(wr)),
            "peak_sep": pair(wr, "peak", "mean_sep"),
            "peak_forty": pair(wr, "peak", "forty"),
        },
    }
    with open(OUT / "te_gauntlet_circus_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
