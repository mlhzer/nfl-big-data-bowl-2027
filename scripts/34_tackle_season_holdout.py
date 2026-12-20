"""Season-split tackle checks for the OL wave burst sack link."""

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
OL_POS = {"T", "G", "C", "EXTRA_OL"}


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=6):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"]
    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    ol["pressure"] = as_bool(ol.pressure_allowed).astype(float)
    ol["sack_allowed"] = num(ol.sack_allowed)
    season = ol.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"),
        sack_rate=("sack_allowed", "mean"),
        pressure_rate=("pressure", "mean"),
    ).reset_index()

    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    base = wave.merge(players[["nfl_id", "display_name", "nfl_position"]], on="nfl_id")
    tackles = base[base.nfl_position == "T"].copy()
    career = tackles.merge(outcomes[["nfl_id", "pass_block_snaps", "sack_rate", "pressure_rate"]], on="nfl_id")
    career = career[career.pass_block_snaps.fillna(0) >= 40]

    merged = season.merge(tackles, on="nfl_id")
    report = {
        "career_tackles": {
            "sack": pair(career, "burst_1s", "sack_rate", min_n=8),
            "pressure": pair(career, "burst_1s", "pressure_rate", min_n=8),
            "features_vs_sack": {},
        },
        "rookie_tackles": {},
        "season_2025_tackles": {},
        "by_draft_and_season": {},
        "class_2024_stability": {},
    }
    for feat in [
        "burst_1s",
        "plant_burst_max",
        "plant_burst_mean",
        "slide_peak",
        "slide_mean",
        "finish_peak",
        "early_peak_4s",
        "n_plants",
        "slide_path_yd",
    ]:
        report["career_tackles"]["features_vs_sack"][feat] = pair(career, feat, "sack_rate", min_n=8)

    rookie = merged[(merged.season == merged.draft_year) & (merged.snaps >= 40)]
    report["rookie_tackles"] = {
        "all_sack": pair(rookie, "burst_1s", "sack_rate", min_n=8),
        "all_pressure": pair(rookie, "burst_1s", "pressure_rate", min_n=8),
        "years": {str(int(y)): pair(g, "burst_1s", "sack_rate") for y, g in rookie.groupby("draft_year")},
    }

    s2025 = merged[(merged.season == 2025) & (merged.snaps >= 40)]
    report["season_2025_tackles"] = {
        "all_sack": pair(s2025, "burst_1s", "sack_rate", min_n=8),
        "by_draft_year": {str(int(y)): pair(g, "burst_1s", "sack_rate") for y, g in s2025.groupby("draft_year")},
    }

    for (draft, seas), g in merged.groupby(["draft_year", "season"]):
        use = g[g.snaps >= 40]
        report["by_draft_and_season"][f"{int(draft)}_{int(seas)}"] = {
            "sack": pair(use, "burst_1s", "sack_rate"),
            "pressure": pair(use, "burst_1s", "pressure_rate"),
        }

    t24 = tackles[tackles.draft_year == 2024]
    a = season[(season.season == 2024) & (season.snaps >= 40)]
    b = season[(season.season == 2025) & (season.snaps >= 40)]
    both = t24.merge(a, on="nfl_id").merge(b, on="nfl_id", suffixes=("_2024", "_2025"))
    report["class_2024_stability"] = {
        "n": int(len(both)),
        "sack": pair(both, "sack_rate_2024", "sack_rate_2025"),
        "pressure": pair(both, "pressure_rate_2024", "pressure_rate_2025"),
        "burst_sack_2024": pair(both, "burst_1s", "sack_rate_2024"),
        "burst_sack_2025": pair(both, "burst_1s", "sack_rate_2025"),
    }

    with open(OUT / "tackle_season_holdout_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
