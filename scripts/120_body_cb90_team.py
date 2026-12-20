"""Leave-one-player and team-adjusted checks for BODY_CONTROL and CB 90.

BODY_CONTROL first-second displacement vs pressure stays the DL Combine
companion. CB 90 time-to-5 vs coverage EPA stays the CB primary.
"""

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
BODY = "BODY_CONTROL_DRILL"
DRILL90 = "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
CB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}
EDGE = {"DE", "OLB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def leave_one(df, a, b) -> dict:
    d = df[[a, b, "nfl_id"]].dropna()
    rhos = []
    for nfl_id in d.nfl_id:
        sub = d[d.nfl_id != nfl_id]
        rho, _ = spearmanr(sub[a], sub[b])
        rhos.append(float(rho))
    return {"n": int(len(d)), "min": min(rhos), "max": max(rhos)} if rhos else {"n": 0}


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


def onset_time_to_5(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    return float(t5[0] * 0.1) if t5.size else np.nan


def team_adjust(snaps, outcome):
    team = snaps.groupby(["season", "team_abbr"])[outcome].mean().rename("team_y").reset_index()
    player = snaps.groupby(["nfl_id", "season", "team_abbr"])[outcome].mean().rename("player_y").reset_index()
    player = player.merge(team, on=["season", "team_abbr"])
    player["adj"] = player.player_y - player.team_y
    return player.groupby("nfl_id").adj.mean()


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER")].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    locked = pd.read_csv(OUT / "cb_transition_players.csv")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()

    body_rows = []
    for _, g in tracking[tracking.drill_name.eq(BODY)].groupby("event_id"):
        body_rows.append({"nfl_id": int(g.nfl_id.iloc[0]), "body_disp": onset_disp(g)})
    body = pd.DataFrame(body_rows).groupby("nfl_id").body_disp.mean().reset_index()
    t90_rows = []
    for _, g in tracking[tracking.drill_name.eq(DRILL90)].groupby("event_id"):
        t90_rows.append({"nfl_id": int(g.nfl_id.iloc[0]), "t90": onset_time_to_5(g)})
    t90 = pd.DataFrame(t90_rows).groupby("nfl_id").t90.mean().reset_index()

    rush = reg[reg.player_get_off.notna() & reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    rush["got_pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    cov = reg[
        reg.lined_up_position.astype(str).isin(CB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ].copy()
    cov["epa"] = num(cov.expected_points_added)

    dl = (
        players.merge(combine[["nfl_id", "combine_position"]], on="nfl_id", how="left")
        .merge(outcomes[["nfl_id", "rush_snaps", "pressure_rate_def"]], on="nfl_id", how="left")
        .merge(body, on="nfl_id", how="left")
        .merge(team_adjust(rush, "got_pressure").rename("adj_pressure"), on="nfl_id", how="left")
    )
    dl40 = dl[(dl.combine_position == "DL") & (dl.rush_snaps.fillna(0) >= 40)].copy()
    cb40 = locked.merge(t90, on="nfl_id", how="left").merge(
        team_adjust(cov, "epa").rename("adj_epa"), on="nfl_id", how="left"
    )
    cb40 = cb40[cb40.cov_pass_snaps.fillna(0) >= 40].copy()
    report = {
        "body_n": int(dl40.body_disp.notna().sum()),
        "body_pressure": pair(dl40, "body_disp", "pressure_rate_def"),
        "body_leave_one": leave_one(dl40, "body_disp", "pressure_rate_def"),
        "body_edge_pressure": pair(dl40[dl40.nfl_position.isin(EDGE)], "body_disp", "pressure_rate_def"),
        "body_interior_pressure": pair(dl40[~dl40.nfl_position.isin(EDGE)], "body_disp", "pressure_rate_def"),
        "body_team_pressure": pair(dl40, "body_disp", "adj_pressure"),
        "cb90_n": int(len(cb40)),
        "cb90_epa": pair(cb40, "t90", "coverage_epa"),
        "cb90_team_epa": pair(cb40, "t90", "adj_epa"),
        "cb90_years_team_epa": {
            str(int(y)): pair(g, "t90", "adj_epa", min_n=6) for y, g in cb40.groupby("draft_year")
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
