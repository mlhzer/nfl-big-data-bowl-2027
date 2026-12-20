"""Re-screen drill features inside football roles, not pooled position labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "outputs"

ROLE_OUTCOMES = {
    "WR": [("mean_sep", 20, "targets"), ("break_mean_sep", 12, "break_targets"), ("catch_rate", 20, "targets")],
    "TE": [("mean_sep", 12, "targets"), ("catch_rate", 12, "targets")],
    "DB": [("def_epa", 40, "coverage_snaps"), ("tackle_rate", 40, "coverage_snaps")],
    "OL": [("pressure_rate", 80, "pass_block_snaps"), ("sack_rate", 80, "pass_block_snaps")],
    "EDGE": [("mean_get_off", 40, "rush_snaps"), ("quick_pressure_rate", 40, "rush_snaps"), ("pressure_rate_def", 40, "rush_snaps")],
    "INTERIOR": [("mean_get_off", 40, "rush_snaps"), ("pressure_rate_def", 40, "rush_snaps")],
}


def role_of(row) -> str:
    pos = str(row.get("nfl_position", ""))
    comb = str(row.get("combine_position", ""))
    if comb == "WR":
        return "WR"
    if comb == "TE":
        return "TE"
    if comb == "DB":
        return "DB"
    if comb == "OL":
        return "OL"
    if pos in {"DE", "OLB"}:
        return "EDGE"
    if pos in {"DT", "NT"}:
        return "INTERIOR"
    return "OTHER"


def main() -> None:
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    players = pd.read_parquet(OUT / "combine_player_features.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    base = players.merge(
        outcomes.drop(columns=[c for c in outcomes.columns if c in players.columns and c != "nfl_id"]),
        on="nfl_id",
        how="left",
    )
    base["role"] = base.apply(role_of, axis=1)

    feat_cols = [
        "peak_speed",
        "burst_1s",
        "peak_accel",
        "time_to_5yds",
        "time_to_8yds",
        "brake_peak",
        "reaccel_peak",
        "path_efficiency",
        "forty_peak_speed",
        "forty_time_to_10yd",
    ]
    rows = []
    for drill, ev in events.groupby("drill_name"):
        agg = ev.groupby("nfl_id")[[c for c in feat_cols if c in ev.columns]].mean()
        merged = base.merge(agg, on="nfl_id", how="inner")
        for role, specs in ROLE_OUTCOMES.items():
            sub = merged[merged["role"] == role]
            for outcome, min_n, count_col in specs:
                use = sub[sub[count_col].fillna(0) >= min_n]
                if outcome not in use.columns:
                    continue
                y = pd.to_numeric(use[outcome], errors="coerce")
                for feat in feat_cols:
                    if feat not in use.columns:
                        continue
                    x = pd.to_numeric(use[feat], errors="coerce")
                    pair = pd.concat([x, y], axis=1).dropna()
                    if len(pair) < 18 or pair.iloc[:, 0].nunique() < 3:
                        continue
                    rho, p = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
                    rows.append(
                        {
                            "role": role,
                            "drill": drill,
                            "feature": feat,
                            "outcome": outcome,
                            "n": int(len(pair)),
                            "spearman": float(rho),
                            "p": float(p),
                        }
                    )
    res = pd.DataFrame(rows).sort_values("p")
    res.to_csv(OUT / "within_role_screen.csv", index=False)
    top = res.head(30)
    print(top.to_string(index=False))
    (OUT / "within_role_top.json").write_text(top.to_json(orient="records", indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
