"""OL wave burst vs pressure and multi-season rates after the 2024 sack fade."""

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


def weighted_rank_corr(df, x, y, w, min_n=8):
    d = df[[x, y, w]].apply(num).dropna()
    if len(d) < min_n:
        return {"n": int(len(d)), "rho": None, "p": None}
    rx = d[x].rank()
    ry = d[y].rank()
    ww = d[w].clip(lower=1)
    mx = np.average(rx, weights=ww)
    my = np.average(ry, weights=ww)
    cov = np.average((rx - mx) * (ry - my), weights=ww)
    vx = np.average((rx - mx) ** 2, weights=ww)
    vy = np.average((ry - my) ** 2, weights=ww)
    rho = float(cov / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else np.nan
    _, p = spearmanr(d[x], d[y])
    return {"n": int(len(d)), "weighted_rank_rho": rho, "unweighted_p": float(p)}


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
    ).reset_index()


def pooled_rate(season, nfl_ids, seasons):
    use = season[(season.nfl_id.isin(nfl_ids)) & (season.season.isin(seasons))]
    return use.groupby("nfl_id").apply(
        lambda g: pd.Series(
            {
                "snaps": g.snaps.sum(),
                "sack_rate": np.average(g.sack_rate, weights=g.snaps),
                "pressure_rate": np.average(g.pressure_rate, weights=g.snaps),
            }
        ),
        include_groups=False,
    ).reset_index()


def main() -> None:
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    season = season_table()
    base = wave.merge(players[["nfl_id", "nfl_position", "display_name", "draft_overall_pick"]], on="nfl_id", how="left")

    report = {
        "pressure_by_draft_and_season": {},
        "sack_by_draft_and_season": {},
        "rookie_pressure": {},
        "nfl_2025": {},
        "year_to_year_stability": {},
        "class_2024_two_season": {},
        "class_2023_career": {},
    }

    merged = season.merge(base, on="nfl_id", how="inner")
    for (draft, seas), g in merged.groupby(["draft_year", "season"]):
        use = g[g.snaps >= 40]
        key = f"{int(draft)}_{int(seas)}"
        report["pressure_by_draft_and_season"][key] = pair(use, "burst_1s", "pressure_rate")
        report["sack_by_draft_and_season"][key] = pair(use, "burst_1s", "sack_rate")

    rookie = merged[merged.season == merged.draft_year]
    rookie40 = rookie[rookie.snaps >= 40]
    report["rookie_pressure"] = {
        "all": pair(rookie40, "burst_1s", "pressure_rate"),
        "years": {str(int(y)): pair(g, "burst_1s", "pressure_rate") for y, g in rookie40.groupby("draft_year")},
        "holdout_2025": pair(rookie40[rookie40.draft_year == 2025], "burst_1s", "pressure_rate"),
    }

    s2025 = merged[merged.season == 2025]
    s2025 = s2025[s2025.snaps >= 40]
    report["nfl_2025"] = {
        "pressure_all": pair(s2025, "burst_1s", "pressure_rate"),
        "sack_all": pair(s2025, "burst_1s", "sack_rate"),
        "pressure_weighted": weighted_rank_corr(s2025, "burst_1s", "pressure_rate", "snaps"),
        "pressure_by_draft_year": {
            str(int(y)): pair(g, "burst_1s", "pressure_rate") for y, g in s2025.groupby("draft_year")
        },
    }

    # Year-to-year outcome stability, same players with >=40 snaps in both seasons.
    for draft, first, second in [(2023, 2023, 2024), (2023, 2024, 2025), (2023, 2023, 2025), (2024, 2024, 2025)]:
        ids = set(base.loc[base.draft_year == draft, "nfl_id"])
        a = season[(season.season == first) & (season.nfl_id.isin(ids)) & (season.snaps >= 40)]
        b = season[(season.season == second) & (season.nfl_id.isin(ids)) & (season.snaps >= 40)]
        both = a.merge(b, on="nfl_id", suffixes=(f"_{first}", f"_{second}"))
        both = both.merge(base[["nfl_id", "burst_1s"]], on="nfl_id")
        key = f"{draft}_{first}_to_{second}"
        report["year_to_year_stability"][key] = {
            "n": int(len(both)),
            "sack": pair(both, f"sack_rate_{first}", f"sack_rate_{second}"),
            "pressure": pair(both, f"pressure_rate_{first}", f"pressure_rate_{second}"),
            f"burst_sack_{first}": pair(both, "burst_1s", f"sack_rate_{first}"),
            f"burst_sack_{second}": pair(both, "burst_1s", f"sack_rate_{second}"),
            f"burst_pressure_{first}": pair(both, "burst_1s", f"pressure_rate_{first}"),
            f"burst_pressure_{second}": pair(both, "burst_1s", f"pressure_rate_{second}"),
        }

    ids24 = set(base.loc[base.draft_year == 2024, "nfl_id"])
    two = pooled_rate(season, ids24, [2024, 2025])
    two = two.merge(base, on="nfl_id")
    two40 = two[two.snaps >= 40]
    report["class_2024_two_season"] = {
        "n": int(len(two40)),
        "sack": pair(two40, "burst_1s", "sack_rate"),
        "pressure": pair(two40, "burst_1s", "pressure_rate"),
        "sack_weighted": weighted_rank_corr(two40, "burst_1s", "sack_rate", "snaps"),
        "pressure_weighted": weighted_rank_corr(two40, "burst_1s", "pressure_rate", "snaps"),
        "by_position": {
            str(pos): {
                "sack": pair(g, "burst_1s", "sack_rate"),
                "pressure": pair(g, "burst_1s", "pressure_rate"),
            }
            for pos, g in two40.groupby("nfl_position")
        },
    }

    ids23 = set(base.loc[base.draft_year == 2023, "nfl_id"])
    career23 = pooled_rate(season, ids23, [2023, 2024, 2025]).merge(base, on="nfl_id")
    career23 = career23[career23.snaps >= 40]
    report["class_2023_career"] = {
        "sack": pair(career23, "burst_1s", "sack_rate"),
        "pressure": pair(career23, "burst_1s", "pressure_rate"),
    }

    # 2024 class 2025: tackles vs interior, pressure and sack.
    y24_2025 = s2025[s2025.draft_year == 2024]
    report["class_2024_season_2025_positions"] = {
        str(pos): {
            "sack": pair(g, "burst_1s", "sack_rate"),
            "pressure": pair(g, "burst_1s", "pressure_rate"),
        }
        for pos, g in y24_2025.groupby("nfl_position")
    }

    with open(OUT / "ol_pressure_multiseason_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
