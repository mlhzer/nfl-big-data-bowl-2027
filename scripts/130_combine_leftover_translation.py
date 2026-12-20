"""Do locked Combine DL clocks recover leftover Sunday get-off?

Locked clocks stay the clocks already named in FINDINGS. Sunday leftover
get-off is the residual after forty and EDGE/interior. Combine translation
is a companion check. Do not switch a locked Combine clock after seeing
these leftovers.
"""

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


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3 or d[b].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual_pair(df, feat, y, controls, min_n=15):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < min_n:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def onset_disp(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    x = num(d.x).to_numpy(float)
    y = num(d.y).to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    end = min(onset + 10, len(s) - 1)
    return float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan


def player_disp(tracking, drill):
    clips = tracking[tracking.drill_name.eq(drill)]
    rows = []
    for _, g in clips.groupby("event_id"):
        rows.append({"nfl_id": int(g.nfl_id.iloc[0]), "disp": onset_disp(g)})
    if not rows:
        return pd.DataFrame(columns=["nfl_id", "disp"])
    return pd.DataFrame(rows).groupby("nfl_id").disp.mean().reset_index()


def main() -> None:
    board = pd.read_csv(OUT / "dl_burst_window_players.csv")
    for col in [
        "rush_snaps",
        "sunday_disp_1s",
        "mean_get_off",
        "forty",
        "PASS_RUSH_DRILL__time_to_5yds",
        "RUN_THE_HOOP_DRILL__time_to_5yds",
        "RUN_AND_CLUB_DRILL__time_to_5yds",
        "PASS_RUSH_DRILL__burst_1s",
        "RUN_THE_HOOP_DRILL__burst_1s",
    ]:
        board[col] = num(board[col])
    dl40 = board[(board.combine_position == "DL") & (board.rush_snaps >= 40)].copy()
    complete = dl40.dropna(subset=["sunday_disp_1s", "mean_get_off", "forty"]).copy()
    complete["edge"] = complete.nfl_position.isin(EDGE).astype(int)
    X = sm.add_constant(complete[["forty", "edge"]], has_constant="add")
    complete["get_off_resid"] = sm.OLS(complete["mean_get_off"], X).fit().resid
    complete["disp_resid"] = sm.OLS(complete["sunday_disp_1s"], X).fit().resid

    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER")].copy()
    body = player_disp(tracking, "BODY_CONTROL_DRILL").rename(columns={"disp": "body_disp"})
    zone = player_disp(tracking, "SHORT_ZONE_BREAKS").rename(columns={"disp": "zone_disp"})
    complete = complete.merge(body, on="nfl_id", how="left").merge(zone, on="nfl_id", how="left")

    clocks = {
        "sunday_disp": "sunday_disp_1s",
        "pass_rush_t5": "PASS_RUSH_DRILL__time_to_5yds",
        "hoop_t5": "RUN_THE_HOOP_DRILL__time_to_5yds",
        "club_t5": "RUN_AND_CLUB_DRILL__time_to_5yds",
        "pass_rush_burst": "PASS_RUSH_DRILL__burst_1s",
        "hoop_burst": "RUN_THE_HOOP_DRILL__burst_1s",
        "body_disp": "body_disp",
        "zone_disp": "zone_disp",
    }
    report = {
        "n_complete": int(len(complete)),
        "sunday_leftover_get_off": residual_pair(
            complete, "sunday_disp_1s", "mean_get_off", ["forty", "edge"]
        ),
        "clocks": {},
    }
    for name, col in clocks.items():
        report["clocks"][name] = {
            "raw_get_off": pair(complete, col, "mean_get_off"),
            "leftover_get_off": pair(complete, col, "get_off_resid"),
            "after_forty_pos": residual_pair(complete, col, "mean_get_off", ["forty", "edge"]),
            "vs_sunday_leftover_disp": pair(complete, col, "disp_resid"),
            "years": {
                str(int(y)): pair(g, col, "get_off_resid", min_n=8)
                for y, g in complete.groupby("draft_year")
            },
        }
    (OUT / "combine_leftover_translation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
