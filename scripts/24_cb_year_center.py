"""Year-center CB pedal speed and retest coverage / Sunday links."""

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

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=10):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual(df, feat, y, controls):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < 15:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def year_center(df, col):
    return df[col] - df.groupby("draft_year")[col].transform("median")


def pedal_speeds() -> pd.DataFrame:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION")
    ]
    rows = []
    for _, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        t = np.arange(len(s)) * 0.1
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "speed_2_0": float(np.interp(2.0, t, s)) if t[-1] >= 2.0 else np.nan,
                "speed_1_5": float(np.interp(1.5, t, s)) if t[-1] >= 1.5 else np.nan,
            }
        )
    return pd.DataFrame(rows).groupby("nfl_id").mean(numeric_only=True).reset_index()


def sunday_cb() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"]
    cov = reg[
        reg.lined_up_position.astype(str).isin(["CB", "SLOT_CB"])
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ]
    merged = kin.merge(cov[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
    return merged.groupby("nfl_id").agg(sunday_cov_disp_1s=("disp_1s", "mean")).reset_index()


def main() -> None:
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    db = pd.read_csv(OUT / "db_coverage_players.csv")
    base = (
        cb.merge(pedal_speeds(), on="nfl_id", how="left")
        .merge(sunday_cb(), on="nfl_id", how="left")
        .merge(players[["nfl_id", "draft_overall_pick"]], on="nfl_id", how="left")
        .merge(combine[["nfl_id", "combine_weight", "combine_height"]], on="nfl_id", how="left")
        .merge(db[["nfl_id", "man_share"]], on="nfl_id", how="left")
    )
    base["draft_pick"] = num(base["draft_overall_pick"]).fillna(270)
    base["speed_2_0_yc"] = year_center(base, "speed_2_0")
    base["time_to_5_yc"] = year_center(base, "time_to_5yds")
    base["epa_yc"] = year_center(base, "coverage_epa")
    base["sunday_disp_yc"] = year_center(base, "sunday_cov_disp_1s")
    controls = ["forty", "combine_weight", "combine_height", "draft_pick"]

    report = {
        "n": int(len(base)),
        "year_medians": base.groupby("draft_year")[["speed_2_0", "time_to_5yds", "coverage_epa", "sunday_cov_disp_1s"]].median().to_dict(),
        "raw": {
            "speed_epa": pair(base, "speed_2_0", "coverage_epa"),
            "t5_epa": pair(base, "time_to_5yds", "coverage_epa"),
            "speed_sunday": pair(base, "speed_2_0", "sunday_cov_disp_1s"),
        },
        "year_centered": {
            "speed_yc_epa": pair(base, "speed_2_0_yc", "coverage_epa"),
            "speed_yc_epa_yc": pair(base, "speed_2_0_yc", "epa_yc"),
            "t5_yc_epa_yc": pair(base, "time_to_5_yc", "epa_yc"),
            "speed_yc_sunday_yc": pair(base, "speed_2_0_yc", "sunday_disp_yc"),
            "speed_yc_sunday": pair(base, "speed_2_0_yc", "sunday_cov_disp_1s"),
        },
        "increment_yc": residual(base, "speed_2_0_yc", "epa_yc", controls),
        "years": {},
    }
    # Within-year ranks already tested; record 2024+2025 only after dropping 2023.
    later = base[base.draft_year.isin([2024, 2025])]
    report["drop_2023"] = {
        "speed_epa": pair(later, "speed_2_0", "coverage_epa"),
        "speed_yc_epa_yc": pair(later, "speed_2_0_yc", "epa_yc"),
        "t5_epa": pair(later, "time_to_5yds", "coverage_epa"),
        "increment_yc": residual(later, "speed_2_0_yc", "epa_yc", controls),
    }
    for year, g in base.groupby("draft_year"):
        report["years"][str(int(year))] = {
            "speed_epa": pair(g, "speed_2_0", "coverage_epa", min_n=8),
            "speed_sunday": pair(g, "speed_2_0", "sunday_cov_disp_1s", min_n=8),
        }

    # OL 2025 robustness: year-center burst and retest sack.
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    ol = wave.merge(outcomes.drop(columns=["draft_year"]), on="nfl_id", how="left")
    ol40 = ol[ol.pass_block_snaps.fillna(0) >= 40].copy()
    ol40["burst_yc"] = year_center(ol40, "burst_1s")
    ol40["sack_yc"] = year_center(ol40, "sack_rate")
    report["ol"] = {
        "burst_yc_sack_yc": pair(ol40, "burst_yc", "sack_yc"),
        "burst_sack": pair(ol40, "burst_1s", "sack_rate"),
        "y2025_burst_sack": pair(ol40[ol40.draft_year == 2025], "burst_1s", "sack_rate", min_n=8),
        "y2025_burst_yc_sack_yc": pair(ol40[ol40.draft_year == 2025], "burst_yc", "sack_yc", min_n=8),
        "drop_short_2025": pair(
            ol40[~((ol40.draft_year == 2025) & (ol40.duration_s < 11.0))],
            "burst_1s",
            "sack_rate",
        ),
    }

    with open(OUT / "cb_year_center_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
