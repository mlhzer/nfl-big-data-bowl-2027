"""OL wave burst holdout by position and year. Wave drill has one attempt per player."""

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
OL_POS = {"T", "G", "C"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def loo(df, a, b):
    rows = []
    for i, row in df.iterrows():
        rec = pair(df.drop(i), a, b, min_n=6)
        rec["dropped"] = row["display_name"]
        rows.append(rec)
    rhos = [r["rho"] for r in rows if r["rho"] is not None]
    return {
        "rows": rows,
        "rho_min": float(min(rhos)) if rhos else None,
        "rho_max": float(max(rhos)) if rhos else None,
        "all_negative": bool(rhos) and all(r < 0 for r in rhos),
        "any_p_ge_0_05": any((r["p"] is not None and r["p"] >= 0.05) for r in rows),
    }


def main() -> None:
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    base = wave.merge(players[["nfl_id", "display_name", "nfl_position"]], on="nfl_id")
    base = base.merge(outcomes[["nfl_id", "pass_block_snaps", "sack_rate", "pressure_rate"]], on="nfl_id", how="left")
    ol = base[base.nfl_position.isin(OL_POS) & (base.pass_block_snaps.fillna(0) >= 40)].copy()

    tracking = pd.read_parquet(PROC / "combine_tracking.parquet", columns=["nfl_id", "event_id", "drill_name", "entity_type"])
    wave_tr = tracking[
        (tracking.entity_type == "PLAYER") & (tracking.drill_name == "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE")
    ]
    attempts = wave_tr.groupby("nfl_id").event_id.nunique()

    report = {
        "n": int(len(ol)),
        "wave_attempts_per_player": {str(int(k)): int(v) for k, v in attempts.value_counts().to_dict().items()},
        "career_by_position": {},
        "year_by_position": {},
        "holdout_2025": {},
    }
    for pos, g in ol.groupby("nfl_position"):
        report["career_by_position"][str(pos)] = {
            "sack": pair(g, "burst_1s", "sack_rate"),
            "pressure": pair(g, "burst_1s", "pressure_rate"),
        }
    for (year, pos), g in ol.groupby(["draft_year", "nfl_position"]):
        report["year_by_position"][f"{int(year)}_{pos}"] = {
            "sack": pair(g, "burst_1s", "sack_rate", min_n=6),
            "pressure": pair(g, "burst_1s", "pressure_rate", min_n=6),
        }

    y2025 = ol[ol.draft_year == 2025]
    report["holdout_2025"] = {
        "all_sack": pair(y2025, "burst_1s", "sack_rate"),
        "all_pressure": pair(y2025, "burst_1s", "pressure_rate"),
        "snaps_ge_80_sack": pair(y2025[y2025.pass_block_snaps >= 80], "burst_1s", "sack_rate"),
        "snaps_ge_200_sack": pair(y2025[y2025.pass_block_snaps >= 200], "burst_1s", "sack_rate"),
        "loo_all": {k: v for k, v in loo(y2025, "burst_1s", "sack_rate").items() if k != "rows"},
        "tackles": pair(y2025[y2025.nfl_position == "T"], "burst_1s", "sack_rate", min_n=6),
        "guards": pair(y2025[y2025.nfl_position == "G"], "burst_1s", "sack_rate", min_n=6),
        "loo_tackles": loo(y2025[y2025.nfl_position == "T"], "burst_1s", "sack_rate"),
    }

    with open(OUT / "ol_position_year_holdout_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    slim = dict(report)
    slim["holdout_2025"] = {k: v for k, v in report["holdout_2025"].items() if k != "loo_tackles"}
    slim["holdout_2025"]["loo_tackles"] = {
        k: report["holdout_2025"]["loo_tackles"][k] for k in ["rho_min", "rho_max", "all_negative", "any_p_ge_0_05"]
    }
    print(json.dumps(slim, indent=2))
    print("2025 tackle LOO")
    for rec in report["holdout_2025"]["loo_tackles"]["rows"]:
        print(rec)


if __name__ == "__main__":
    main()
