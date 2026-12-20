"""Team-adjusted checks for remaining locked boards.

Primary outcomes stay unchanged. Team adjustment subtracts the team-season
mean of the same snap set. Do not switch clocks after seeing these rates.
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
WAVE = "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"
BODY = "BODY_CONTROL_DRILL"
OL_POS = {"T", "G", "C"}
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
CB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def wave_burst(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    if len(s) <= 10:
        return np.nan
    gain = s[10:] - s[:-10]
    return float(np.nanmax(gain)) if np.isfinite(gain).any() else np.nan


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


def team_adjust(snaps, outcome):
    team = snaps.groupby(["season", "team_abbr"])[outcome].mean().rename("team_y").reset_index()
    player = snaps.groupby(["nfl_id", "season", "team_abbr"])[outcome].mean().rename("player_y").reset_index()
    player = player.merge(team, on=["season", "team_abbr"])
    player["adj"] = player.player_y - player.team_y
    return player.groupby("nfl_id").adj.mean().rename("adj")


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER")].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    cb_locked = pd.read_csv(OUT / "cb_transition_players.csv")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()

    wave_rows = []
    for _, g in tracking[tracking.drill_name.eq(WAVE)].groupby("event_id"):
        wave_rows.append({"nfl_id": int(g.nfl_id.iloc[0]), "burst_1s": wave_burst(g)})
    wave = pd.DataFrame(wave_rows).groupby("nfl_id").burst_1s.mean().reset_index()
    body_rows = []
    for _, g in tracking[tracking.drill_name.eq(BODY)].groupby("event_id"):
        body_rows.append({"nfl_id": int(g.nfl_id.iloc[0]), "body_disp": onset_disp(g)})
    body = pd.DataFrame(body_rows).groupby("nfl_id").body_disp.mean().reset_index()

    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    ol["pressure"] = ol.pressure_allowed.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"]).astype(float)
    ol_adj = team_adjust(ol, "pressure")
    ol_board = (
        players.merge(combine[["nfl_id", "combine_position"]], on="nfl_id", how="left")
        .merge(outcomes[["nfl_id", "pass_block_snaps", "pressure_rate"]], on="nfl_id", how="left")
        .merge(wave, on="nfl_id", how="left")
        .merge(ol_adj, on="nfl_id", how="left")
    )
    ol40 = ol_board[(ol_board.combine_position == "OL") & (ol_board.pass_block_snaps.fillna(0) >= 40)]

    rush = reg[reg.player_get_off.notna() & reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    rush["player_get_off"] = num(rush.player_get_off)
    rush["got_pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    get_off_adj = team_adjust(rush, "player_get_off")
    sunday = (
        kin.merge(rush[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
        .groupby("nfl_id")
        .disp_1s.mean()
        .rename("sunday_disp")
        .reset_index()
    )
    dl_board = (
        players.merge(combine[["nfl_id", "combine_position"]], on="nfl_id", how="left")
        .merge(outcomes[["nfl_id", "rush_snaps", "mean_get_off", "pressure_rate_def"]], on="nfl_id", how="left")
        .merge(body, on="nfl_id", how="left")
        .merge(sunday, on="nfl_id", how="left")
        .merge(get_off_adj, on="nfl_id", how="left")
        .merge(team_adjust(rush, "got_pressure").rename("adj_pressure"), on="nfl_id", how="left")
    )
    dl40 = dl_board[(dl_board.combine_position == "DL") & (dl_board.rush_snaps.fillna(0) >= 40)]

    cov = reg[
        reg.lined_up_position.astype(str).isin(CB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ].copy()
    cov["epa"] = num(cov.expected_points_added)
    cb_adj = team_adjust(cov, "epa")
    cb_board = cb_locked.merge(cb_adj, on="nfl_id", how="left")
    cb40 = cb_board[cb_board.cov_pass_snaps.fillna(0) >= 40]

    report = {
        "ol_wave_pressure": pair(ol40, "burst_1s", "pressure_rate"),
        "ol_wave_team_pressure": pair(ol40, "burst_1s", "adj"),
        "cb45_epa": pair(cb40, "time_to_5yds", "coverage_epa"),
        "cb45_team_epa": pair(cb40, "time_to_5yds", "adj"),
        "body_pressure": pair(dl40, "body_disp", "pressure_rate_def"),
        "body_team_pressure": pair(dl40, "body_disp", "adj_pressure"),
        "sunday_get_off": pair(dl40, "sunday_disp", "mean_get_off"),
        "sunday_team_get_off": pair(dl40, "sunday_disp", "adj"),
        "sunday_years_team_get_off": {
            str(int(y)): pair(g, "sunday_disp", "adj", min_n=6) for y, g in dl40.groupby("draft_year")
        },
        "body_years_team_pressure": {
            str(int(y)): pair(g, "body_disp", "adj_pressure", min_n=6) for y, g in dl40.groupby("draft_year")
        },
        "ol_wave_years_team_pressure": {
            str(int(y)): pair(g, "burst_1s", "adj", min_n=6) for y, g in ol40.groupby("draft_year")
        },
        "cb45_years_team_epa": {
            str(int(y)): pair(g, "time_to_5yds", "adj", min_n=6) for y, g in cb40.groupby("draft_year")
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
