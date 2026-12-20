"""Rookie-season and 2025-season checks for pass-pro mirror time-to-2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402
from importlib.machinery import SourceFileLoader

mirror = SourceFileLoader("mirror", str(Path(__file__).resolve().parent / "35_pass_pro_mirror.py")).load_module()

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


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name.isin(mirror.MIRROR))]
    rows = []
    for _, g in tracking.groupby("event_id"):
        rec = mirror.event_clocks(g)
        rec["nfl_id"] = int(g.nfl_id.iloc[0])
        rec["draft_year"] = int(g.draft_year.iloc[0])
        rows.append(rec)
    clocks = pd.DataFrame(rows)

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

    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    base = clocks.merge(players[["nfl_id", "nfl_position", "draft_overall_pick"]], on="nfl_id")
    base = base.merge(combine[["nfl_id", "forty", "combine_weight"]], on="nfl_id", how="left")
    base = base.merge(wave[["nfl_id", "burst_1s"]].rename(columns={"burst_1s": "wave_burst"}), on="nfl_id", how="left")
    merged = season.merge(base, on="nfl_id")
    merged = merged[merged.nfl_position.isin(OL_POS)]

    rookie = merged[(merged.season == merged.draft_year) & (merged.snaps >= 40)]
    s2025 = merged[(merged.season == 2025) & (merged.snaps >= 40)]
    report = {
        "rookie": {
            "sack": pair(rookie, "time_to_2", "sack_rate"),
            "pressure": pair(rookie, "time_to_2", "pressure_rate"),
            "years": {
                str(int(y)): {
                    "sack": pair(g, "time_to_2", "sack_rate", min_n=6),
                    "pressure": pair(g, "time_to_2", "pressure_rate", min_n=6),
                }
                for y, g in rookie.groupby("draft_year")
            },
            "positions": {
                str(pos): pair(g, "time_to_2", "sack_rate", min_n=6) for pos, g in rookie.groupby("nfl_position")
            },
        },
        "season_2025": {
            "sack": pair(s2025, "time_to_2", "sack_rate"),
            "pressure": pair(s2025, "time_to_2", "pressure_rate"),
            "years": {str(int(y)): pair(g, "time_to_2", "sack_rate", min_n=6) for y, g in s2025.groupby("draft_year")},
        },
        "season_2025_increment": {},
        "by_nfl_season": {},
    }
    for seas, g in merged[merged.snaps >= 40].groupby("season"):
        report["by_nfl_season"][str(int(seas))] = {
            "sack": pair(g, "time_to_2", "sack_rate"),
            "by_draft_year": {str(int(y)): pair(gg, "time_to_2", "sack_rate", min_n=6) for y, gg in g.groupby("draft_year")},
        }
    use = s2025.copy()
    use["draft_pick"] = num(use["draft_overall_pick"]).fillna(270)
    complete = use.dropna(subset=["sack_rate", "time_to_2", "forty", "combine_weight", "draft_pick"])
    report["season_2025_increment"]["n_complete"] = int(len(complete))
    report["season_2025_increment"]["t2_sack"] = pair(complete, "time_to_2", "sack_rate")
    report["season_2025_increment"]["forty_sack"] = pair(complete, "forty", "sack_rate")
    report["season_2025_increment"]["wave_sack"] = pair(complete, "wave_burst", "sack_rate")
    report["season_2025_increment"]["t2_wave"] = pair(complete, "time_to_2", "wave_burst")
    if len(complete) >= 15:
        controls = ["forty", "combine_weight", "draft_pick"]

        def resid(col):
            return sm.OLS(complete[col], sm.add_constant(complete[controls], has_constant="add")).fit().resid

        rho, p = spearmanr(resid("time_to_2"), resid("sack_rate"))
        report["season_2025_increment"]["residual"] = {"n": int(len(complete)), "rho": float(rho), "p": float(p)}
        base_fit = sm.OLS(complete["sack_rate"], sm.add_constant(complete[controls], has_constant="add")).fit()
        plus_fit = sm.OLS(
            complete["sack_rate"], sm.add_constant(complete[controls + ["time_to_2"]], has_constant="add")
        ).fit()
        report["season_2025_increment"]["r2_base"] = float(base_fit.rsquared)
        report["season_2025_increment"]["r2_plus"] = float(plus_fit.rsquared)
        report["season_2025_increment"]["t2_p"] = float(plus_fit.pvalues["time_to_2"])
    with open(OUT / "mirror_rookie_holdout_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
