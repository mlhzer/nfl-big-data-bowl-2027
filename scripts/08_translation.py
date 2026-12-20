"""Combine kinematics vs Sunday kinematics vs role outcomes."""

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

PAIRS = {
    "WR": [
        ("FORTY_YARD_DASH__forty_peak_speed__best", "game_peak_speed_p90"),
        ("SKILL_DRILLS_WR__burst_1s__best", "game_burst_1s"),
        ("SKILL_DRILLS_WR__peak_speed__best", "game_peak_speed_p90"),
    ],
    "DB": [
        ("FORTY_YARD_DASH__forty_peak_speed__best", "game_peak_speed_p90"),
        ("SKILL_DRILLS_DB__burst_1s__best", "game_burst_1s"),
        ("SKILL_DRILLS_DB__time_to_5yds__best", "game_time_to_4yds"),
    ],
    "OL": [
        ("FORTY_YARD_DASH__forty_peak_speed__best", "game_peak_speed_p90"),
        ("SKILL_DRILLS_OL__reaccel_peak__best", "game_peak_accel"),
        ("SHORT_SHUTTLE__speed_drop_cod__mean", "game_peak_brake"),
    ],
    "DL": [
        ("FORTY_YARD_DASH__forty_peak_speed__best", "game_peak_speed_p90"),
        ("SKILL_DRILLS_DL__burst_1s__best", "game_burst_1s"),
        ("SKILL_DRILLS_DL__time_to_5yds__best", "game_time_to_4yds"),
        ("THREE_CONE_DRILL__time_to_5yds__best", "game_time_to_4yds"),
    ],
    "TE": [
        ("FORTY_YARD_DASH__forty_peak_speed__best", "game_peak_speed_p90"),
        ("SKILL_DRILLS_TE__peak_speed__best", "game_peak_speed_p90"),
    ],
}

GAME_TO_OUTCOME = {
    "WR": [("game_peak_speed_p90", "mean_sep", 1), ("game_burst_1s", "mean_sep", 1), ("game_speed_at_pass", "catch_rate", 1)],
    "DB": [("game_peak_speed_p90", "def_epa", -1), ("game_burst_1s", "tackle_rate", 1)],
    "OL": [("game_burst_1s", "pressure_rate", -1), ("game_peak_accel", "pressure_rate", -1)],
    "DL": [("game_burst_1s", "pressure_rate_def", 1), ("game_time_to_4yds", "mean_get_off", 1), ("game_disp_1s", "quick_pressure_rate", 1)],
    "TE": [("game_peak_speed_p90", "mean_sep", 1)],
}


def corr(df, a, b):
    pair = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 15 or pair[a].nunique() < 3 or pair[b].nunique() < 3:
        return {"n": int(len(pair)), "spearman": None, "p": None}
    rho, p = spearmanr(pair[a], pair[b])
    return {"n": int(len(pair)), "spearman": float(rho), "p": float(p)}


def main() -> None:
    comb = pd.read_parquet(OUT / "combine_player_features.parquet")
    game = pd.read_parquet(OUT / "game_player_kinematics.parquet")
    outc = pd.read_parquet(OUT / "player_outcomes.parquet")
    df = comb.merge(game, on="nfl_id", how="left").merge(
        outc.drop(columns=[c for c in outc.columns if c in comb.columns and c != "nfl_id"]),
        on="nfl_id",
        how="left",
    )
    rows = []
    for pos, pairs in PAIRS.items():
        sub = df[df["combine_position"] == pos]
        for a, b in pairs:
            if a not in sub.columns or b not in sub.columns:
                continue
            rec = corr(sub, a, b)
            rec.update({"pos": pos, "combine": a, "sunday": b, "link": "combine_to_sunday_movement"})
            rows.append(rec)
    for pos, triples in GAME_TO_OUTCOME.items():
        sub = df[df["combine_position"] == pos]
        for a, b, sign in triples:
            if a not in sub.columns or b not in sub.columns:
                continue
            tmp = sub.copy()
            tmp["_y"] = pd.to_numeric(tmp[b], errors="coerce") * sign
            rec = corr(tmp, a, "_y")
            rec.update({"pos": pos, "combine": a, "sunday": b, "link": "sunday_movement_to_outcome"})
            rows.append(rec)

    # Direct: DL pass-rush drill vs outcomes already known; add Sunday burst as mediator check.
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "translation_links.csv", index=False)
    print(res.to_string(index=False))
    (OUT / "translation_links.json").write_text(res.to_json(orient="records", indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
