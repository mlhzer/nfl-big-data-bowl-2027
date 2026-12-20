"""OL wave burst vs sack and pressure by NFL season."""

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


def main() -> None:
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"]
    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin({"T", "G", "C", "EXTRA_OL"})].copy()
    ol["sack"] = num(ol.sack_allowed)
    ol["pressure"] = ol.pressure_allowed.astype(str).str.lower().isin(["true", "1", "1.0"]).astype(float)
    season = ol.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"), sack_rate=("sack", "mean"), pressure_rate=("pressure", "mean")
    ).reset_index()
    base = wave.merge(players[["nfl_id", "nfl_position"]], on="nfl_id")
    merged = season.merge(base, on="nfl_id")
    merged = merged[merged.nfl_position.isin({"T", "G", "C"}) & (merged.snaps >= 40)]

    report = {"by_nfl_season": {}}
    for seas, g in merged.groupby("season"):
        report["by_nfl_season"][str(int(seas))] = {
            "sack": pair(g, "burst_1s", "sack_rate"),
            "pressure": pair(g, "burst_1s", "pressure_rate"),
            "by_draft_year": {
                str(int(y)): {
                    "sack": pair(gg, "burst_1s", "sack_rate", min_n=6),
                    "pressure": pair(gg, "burst_1s", "pressure_rate", min_n=6),
                }
                for y, gg in g.groupby("draft_year")
            },
            "by_position": {
                str(pos): pair(gg, "burst_1s", "sack_rate", min_n=6) for pos, gg in g.groupby("nfl_position")
            },
        }
    with open(OUT / "ol_wave_nfl_season_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
