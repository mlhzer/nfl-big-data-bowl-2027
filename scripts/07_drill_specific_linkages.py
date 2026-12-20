"""Drill-name specific Combine features vs Sunday role outcomes."""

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

OUT = ROOT / "outputs"

DRILL_FOCUS = {
    "DL": [
        "PASS_RUSH_DRILL",
        "RUN_THE_HOOP_DRILL",
        "RUN_AND_CLUB_DRILL",
        "FOUR_BAG_AGILITY_DRILL",
        "THREE_CONE_DRILL",
        "FORTY_YARD_DASH",
    ],
    "OL": [
        "PASS_PRO_MIRROR_DRILL",
        "PASS_PRO-MIRROR_DRILL",
        "PASS_RUSH_DROP",
        "SHORT_SHUTTLE",
        "THREE_CONE_DRILL",
        "FORTY_YARD_DASH",
    ],
    "DB": [
        "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION",
        "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL",
        "W_DRILL",
        "FORTY_YARD_DASH",
    ],
    "WR": [
        "CURL_ROUTE_RIGHT",
        "COMEBACK_ROUTE_RIGHT",
        "SLANT_ROUTE_LEFT",
        "SPEED_OUT_ROUTE_LEFT",
        "POST_CORNER_ROUTE_RIGHT",
        "GO_ROUTE_RIGHT",
        "FORTY_YARD_DASH",
    ],
}

OUTCOMES = {
    "DL": [("pressure_rate_def", 1, "rush_snaps", 40), ("mean_get_off", -1, "rush_snaps", 40), ("quick_pressure_rate", 1, "rush_snaps", 40)],
    "OL": [("pressure_rate", -1, "pass_block_snaps", 80), ("mean_time_to_pressure_allowed", 1, "pass_block_snaps", 80), ("sack_rate", -1, "pass_block_snaps", 80)],
    "DB": [("def_epa", -1, "coverage_snaps", 40), ("tackle_rate", 1, "coverage_snaps", 40)],
    "WR": [("mean_sep", 1, "targets", 20), ("break_mean_sep", 1, "break_targets", 12), ("catch_rate", 1, "targets", 20)],
}

FEATS = [
    "peak_speed",
    "burst_1s",
    "peak_accel",
    "time_to_5yds",
    "time_to_8yds",
    "brake_peak",
    "reaccel_peak",
    "min_speed_cod",
    "speed_drop_cod",
    "burst_after_cod",
    "path_efficiency",
    "forty_time_to_10yd",
    "forty_speed_at_10yd",
]


def residualize(y, X):
    df = pd.concat([y, X], axis=1).dropna()
    if len(df) < 15:
        return pd.Series(np.nan, index=y.index)
    fit = sm.OLS(df.iloc[:, 0], sm.add_constant(df.iloc[:, 1:], has_constant="add")).fit()
    out = pd.Series(np.nan, index=y.index)
    out.loc[df.index] = fit.resid
    return out


def main() -> None:
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    players = pd.read_parquet(OUT / "combine_player_features.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    base = players.merge(
        outcomes.drop(columns=[c for c in outcomes.columns if c in players.columns and c != "nfl_id"]),
        on="nfl_id",
        how="left",
    )
    base["draft_overall_pick"] = pd.to_numeric(base["draft_overall_pick"], errors="coerce").fillna(270)

    rows = []
    for pos, drills in DRILL_FOCUS.items():
        sub_players = base[base["combine_position"] == pos]
        for drill in drills:
            ev = events[events["drill_name"] == drill]
            if ev.empty:
                continue
            agg = ev.groupby("nfl_id")[ [c for c in FEATS if c in ev.columns] ].mean()
            merged = sub_players.merge(agg, on="nfl_id", how="inner", suffixes=("", "_drill"))
            for outcome, sign, count_col, min_n in OUTCOMES[pos]:
                m = merged[merged[count_col].fillna(0) >= min_n]
                if outcome not in m.columns:
                    continue
                y = pd.to_numeric(m[outcome], errors="coerce") * sign
                baseline = m[["forty", "combine_weight", "draft_overall_pick", "ngs_athleticism_score"]].apply(pd.to_numeric, errors="coerce")
                for feat in FEATS:
                    if feat not in m.columns:
                        continue
                    x = pd.to_numeric(m[feat], errors="coerce")
                    pair = pd.concat([x, y], axis=1).dropna()
                    if len(pair) < 18 or pair.iloc[:, 0].nunique() < 3:
                        continue
                    rho, p = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
                    xr = residualize(x, baseline)
                    yr = residualize(y, baseline)
                    pair2 = pd.concat([xr, yr], axis=1).dropna()
                    if len(pair2) >= 18:
                        rho_i, p_i = spearmanr(pair2.iloc[:, 0], pair2.iloc[:, 1])
                    else:
                        rho_i, p_i = (np.nan, np.nan)
                    rows.append(
                        {
                            "pos": pos,
                            "drill": drill,
                            "outcome": outcome,
                            "feature": feat,
                            "n": int(len(pair)),
                            "spearman": float(rho),
                            "p": float(p),
                            "spearman_inc": float(rho_i) if rho_i == rho_i else np.nan,
                            "p_inc": float(p_i) if p_i == p_i else np.nan,
                        }
                    )
    res = pd.DataFrame(rows).sort_values("p_inc")
    res.to_csv(OUT / "drill_specific_linkages.csv", index=False)
    print(res.head(30).to_string(index=False))
    (OUT / "drill_specific_top.json").write_text(res.head(40).to_json(orient="records", indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
