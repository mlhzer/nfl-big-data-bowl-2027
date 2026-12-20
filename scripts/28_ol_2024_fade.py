"""Diagnose why the 2024 OL class fade appears in the 2025 NFL season."""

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
OL_POS = {"T", "G", "C", "EXTRA_OL"}


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def season_table() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"]
    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    ol["pressure"] = as_bool(ol.pressure_allowed).astype(float)
    ol["sack_allowed"] = num(ol.sack_allowed)
    return ol.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"),
        sack_rate=("sack_allowed", "mean"),
        pressure_rate=("pressure", "mean"),
        teams=("team_abbr", "nunique"),
    ).reset_index()


def main() -> None:
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    season = season_table()
    base = wave.merge(players[["nfl_id", "nfl_position", "display_name"]], on="nfl_id", how="left")
    y2024 = base[base.draft_year == 2024].copy()

    s24 = season[season.season == 2024].rename(columns={"snaps": "snaps_2024", "sack_rate": "sack_2024", "pressure_rate": "pressure_2024", "teams": "teams_2024"})
    s25 = season[season.season == 2025].rename(columns={"snaps": "snaps_2025", "sack_rate": "sack_2025", "pressure_rate": "pressure_2025", "teams": "teams_2025"})
    m = y2024.merge(s24, on="nfl_id", how="left").merge(s25, on="nfl_id", how="left")
    both = m[(m.snaps_2024.fillna(0) >= 40) & (m.snaps_2025.fillna(0) >= 40)].copy()

    report = {
        "n_2024_class_wave": int(len(y2024)),
        "n_both_seasons_40": int(len(both)),
        "burst_sack_2024": pair(m[m.snaps_2024.fillna(0) >= 40], "burst_1s", "sack_2024"),
        "burst_sack_2025": pair(m[m.snaps_2025.fillna(0) >= 40], "burst_1s", "sack_2025"),
        "burst_sack_2025_same_players": pair(both, "burst_1s", "sack_2025"),
        "burst_sack_2024_same_players": pair(both, "burst_1s", "sack_2024"),
        "outcome_stability_sack": pair(both, "sack_2024", "sack_2025"),
        "outcome_stability_pressure": pair(both, "pressure_2024", "pressure_2025"),
        "by_position_2025": {},
        "loo_2025": [],
    }
    use25 = m[m.snaps_2025.fillna(0) >= 40]
    for pos, g in use25.groupby("nfl_position"):
        report["by_position_2025"][str(pos)] = pair(g, "burst_1s", "sack_2025")
    for i, row in use25.iterrows():
        rec = pair(use25.drop(i), "burst_1s", "sack_2025")
        rec["dropped"] = row["display_name"]
        report["loo_2025"].append(rec)
    if report["loo_2025"]:
        rhos = [r["rho"] for r in report["loo_2025"] if r["rho"] is not None]
        report["loo_2025_range"] = [float(min(rhos)), float(max(rhos))] if rhos else None

    report["board"] = use25.sort_values("burst_1s")[
        ["display_name", "nfl_position", "burst_1s", "snaps_2024", "sack_2024", "snaps_2025", "sack_2025"]
    ].to_dict(orient="records")

    with open(OUT / "ol_2024_fade_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    slim = {k: report[k] for k in report if k not in {"board", "loo_2025"}}
    print(json.dumps(slim, indent=2))
    print(pd.DataFrame(report["board"]).to_string(index=False))


if __name__ == "__main__":
    main()
