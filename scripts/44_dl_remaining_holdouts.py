"""Hold out remaining DL drill clocks against get-off, pressure, forty, and position."""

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
EDGE = {"DE", "OLB"}
INTERIOR = {"DT", "NT"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def increment(df, feat, y, controls):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < 18:
        return {"n": int(len(use))}
    def resid(col):
        return sm.OLS(use[col], sm.add_constant(use[controls], has_constant="add")).fit().resid
    rho, p = spearmanr(resid(feat), resid(y))
    base = sm.OLS(use[y], sm.add_constant(use[controls], has_constant="add")).fit()
    plus = sm.OLS(use[y], sm.add_constant(use[controls + [feat]], has_constant="add")).fit()
    return {
        "n": int(len(use)),
        "resid_rho": float(rho),
        "resid_p": float(p),
        "r2_base": float(base.rsquared),
        "r2_plus": float(plus.rsquared),
        "feat_p": float(plus.pvalues[feat]),
    }


def clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    end = min(onset + 10, len(s) - 1)
    t5 = np.where(s[onset:] >= 5.0)[0]
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "draft_year": int(d.draft_year.iloc[0]),
        "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan,
        "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "peak": float(np.nanmax(s)),
        "start": float(s[0]),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"]
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    controls = ["forty", "combine_weight", "combine_height", "draft_pick"]
    report = {}

    for drill in ["BODY_CONTROL_DRILL", "RUN_AND_CLUB_DRILL", "FOUR_BAG_AGILITY_DRILL"]:
        recs = [clocks(g) for _, g in tracking[tracking.drill_name == drill].groupby("event_id")]
        events = pd.DataFrame(recs)
        player = events.groupby("nfl_id")[["disp_1s", "time_to_5", "peak"]].mean().reset_index()
        board = outcomes.merge(player, on="nfl_id")
        board["draft_pick"] = num(board["draft_overall_pick"]).fillna(270)
        dl = board[(board.combine_position == "DL") & (board.rush_snaps.fillna(0) >= 40)].copy()
        rec = {
            "n_events": int(len(events)),
            "n": int(len(dl)),
            "median_start": float(events.start.median()),
            "disp_get_off": pair(dl, "disp_1s", "mean_get_off"),
            "t5_get_off": pair(dl, "time_to_5", "mean_get_off"),
            "peak_get_off": pair(dl, "peak", "mean_get_off"),
            "disp_pressure": pair(dl, "disp_1s", "pressure_rate_def"),
            "peak_pressure": pair(dl, "peak", "pressure_rate_def"),
            "disp_forty": pair(dl, "disp_1s", "forty"),
            "peak_forty": pair(dl, "peak", "forty"),
            "t5_forty": pair(dl, "time_to_5", "forty"),
            "increment": {
                "disp_get_off": increment(dl, "disp_1s", "mean_get_off", controls),
                "peak_get_off": increment(dl, "peak", "mean_get_off", controls),
                "t5_get_off": increment(dl, "time_to_5", "mean_get_off", controls),
                "disp_pressure": increment(dl, "disp_1s", "pressure_rate_def", controls),
                "peak_pressure": increment(dl, "peak", "pressure_rate_def", controls),
            },
            "edge": {
                "n": int(dl.nfl_position.isin(EDGE).sum()),
                "disp_get_off": pair(dl[dl.nfl_position.isin(EDGE)], "disp_1s", "mean_get_off"),
                "disp_pressure": pair(dl[dl.nfl_position.isin(EDGE)], "disp_1s", "pressure_rate_def"),
                "peak_get_off": pair(dl[dl.nfl_position.isin(EDGE)], "peak", "mean_get_off"),
            },
            "interior": {
                "n": int(dl.nfl_position.isin(INTERIOR).sum()),
                "disp_get_off": pair(dl[dl.nfl_position.isin(INTERIOR)], "disp_1s", "mean_get_off"),
                "disp_pressure": pair(dl[dl.nfl_position.isin(INTERIOR)], "disp_1s", "pressure_rate_def"),
                "peak_get_off": pair(dl[dl.nfl_position.isin(INTERIOR)], "peak", "mean_get_off"),
                "increment_disp_pressure": increment(dl[dl.nfl_position.isin(INTERIOR)], "disp_1s", "pressure_rate_def", controls),
                "years_disp_pressure": {
                    str(int(y)): pair(g, "disp_1s", "pressure_rate_def", min_n=6)
                    for y, g in dl[dl.nfl_position.isin(INTERIOR)].groupby("draft_year")
                },
            },
            "years": {},
        }
        for year, g in dl.groupby("draft_year"):
            rec["years"][str(int(year))] = {
                "disp_get_off": pair(g, "disp_1s", "mean_get_off", min_n=6),
                "disp_pressure": pair(g, "disp_1s", "pressure_rate_def", min_n=6),
                "peak_get_off": pair(g, "peak", "mean_get_off", min_n=6),
                "t5_get_off": pair(g, "time_to_5", "mean_get_off", min_n=6),
            }
        # leave-one-out on the pressure link if it is the surviving increment candidate
        loo = []
        for i in dl.index:
            rec_loo = pair(dl.drop(i), "disp_1s", "pressure_rate_def")
            if rec_loo["rho"] is not None:
                loo.append(rec_loo["rho"])
        rec["loo_disp_pressure"] = {"rho_min": float(min(loo)), "rho_max": float(max(loo))} if loo else {}
        report[drill] = rec

    with open(OUT / "dl_remaining_holdout_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
