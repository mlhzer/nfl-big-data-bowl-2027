"""Season-split and snap-weighted checks for the OL wave burst sack link."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
OL_POS = {"T", "G", "C", "EXTRA_OL"}


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=10):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def weighted_rank_corr(df, x, y, w, min_n=10):
    d = df[[x, y, w]].apply(num).dropna()
    if len(d) < min_n:
        return {"n": int(len(d)), "rho": None, "p": None}
    rx = d[x].rank()
    ry = d[y].rank()
    ww = d[w].clip(lower=1)
    # Weighted Pearson of ranks.
    mx = np.average(rx, weights=ww)
    my = np.average(ry, weights=ww)
    cov = np.average((rx - mx) * (ry - my), weights=ww)
    vx = np.average((rx - mx) ** 2, weights=ww)
    vy = np.average((ry - my) ** 2, weights=ww)
    rho = float(cov / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else np.nan
    # Approximate p from unweighted n; report separately from Spearman p.
    _, p = spearmanr(d[x], d[y])
    return {"n": int(len(d)), "weighted_rank_rho": rho, "unweighted_p": float(p)}


def season_outcomes() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    ol["pressure"] = as_bool(ol.pressure_allowed).astype(float)
    ol["sack_allowed"] = num(ol.sack_allowed)
    season = ol.groupby(["nfl_id", "season"]).agg(
        pass_block_snaps=("play_id", "size"),
        sack_rate=("sack_allowed", "mean"),
        pressure_rate=("pressure", "mean"),
    ).reset_index()
    return season


def main() -> None:
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    season = season_outcomes()
    base = wave.merge(players[["nfl_id", "nfl_position", "display_name"]], on="nfl_id", how="left")

    # Career pooled from season table for snap weights.
    career = season.groupby("nfl_id").apply(
        lambda g: pd.Series(
            {
                "career_snaps": g.pass_block_snaps.sum(),
                "career_sack": np.average(g.sack_rate, weights=g.pass_block_snaps),
                "career_pressure": np.average(g.pressure_rate, weights=g.pass_block_snaps),
            }
        ),
        include_groups=False,
    ).reset_index()
    pooled = base.merge(career, on="nfl_id", how="left")
    pooled40 = pooled[pooled.career_snaps.fillna(0) >= 40].copy()

    report = {
        "pooled_unweighted_sack": pair(pooled40, "burst_1s", "career_sack"),
        "pooled_weighted_sack": weighted_rank_corr(pooled40, "burst_1s", "career_sack", "career_snaps"),
        "pooled_unweighted_pressure": pair(pooled40, "burst_1s", "career_pressure"),
        "pooled_weighted_pressure": weighted_rank_corr(pooled40, "burst_1s", "career_pressure", "career_snaps"),
        "rookie_season": {},
        "nfl_season_2025": {},
        "by_draft_and_season": {},
    }

    # Rookie season only: season == draft_year.
    rookie = season.merge(base, on="nfl_id", how="inner")
    rookie = rookie[rookie.season == rookie.draft_year]
    rookie40 = rookie[rookie.pass_block_snaps >= 40]
    report["rookie_season"] = {
        "all": pair(rookie40, "burst_1s", "sack_rate"),
        "weighted": weighted_rank_corr(rookie40, "burst_1s", "sack_rate", "pass_block_snaps"),
        "years": {str(int(y)): pair(g, "burst_1s", "sack_rate") for y, g in rookie40.groupby("draft_year")},
    }

    s2025 = season[season.season == 2025].merge(base, on="nfl_id", how="inner")
    s2025 = s2025[s2025.pass_block_snaps >= 40]
    report["nfl_season_2025"] = {
        "all": pair(s2025, "burst_1s", "sack_rate"),
        "weighted": weighted_rank_corr(s2025, "burst_1s", "sack_rate", "pass_block_snaps"),
        "by_draft_year": {str(int(y)): pair(g, "burst_1s", "sack_rate") for y, g in s2025.groupby("draft_year")},
    }

    for (draft, seas), g in season.merge(base, on="nfl_id").groupby(["draft_year", "season"]):
        use = g[g.pass_block_snaps >= 40]
        report["by_draft_and_season"][f"{int(draft)}_{int(seas)}"] = pair(use, "burst_1s", "sack_rate")

    # 2025 holdout using rookie-season outcomes only.
    te = rookie40[rookie40.draft_year == 2025]
    tr = pooled40[pooled40.draft_year.isin([2023, 2024])]
    report["holdout_rookie_2025"] = pair(te, "burst_1s", "sack_rate")
    report["train_career_2023_24"] = pair(tr, "burst_1s", "career_sack")

    with open(OUT / "ol_season_split_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
