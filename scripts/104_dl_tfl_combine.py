"""Combine clocks versus the locked DL run-snap tackle-for-loss companion.

Sunday first-second displacement stays the locked movement clock. Combine
clocks are already audited pass-rush / body-control quantities. Do not
switch the Sunday get-off primary.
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
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
EDGE = {"DE", "OLB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"])


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def onset_index(s):
    hit = np.where(s >= 1.0)[0]
    return int(hit[0]) if hit.size else 0


def time_to_5(g):
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    onset = onset_index(s)
    t5 = np.where(s[onset:] >= 5.0)[0]
    return float(t5[0] * 0.1) if t5.size else np.nan


def disp_1s(g):
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    x = num(d.x).to_numpy(float)
    y = num(d.y).to_numpy(float)
    onset = onset_index(s)
    end = min(onset + 10, len(d) - 1)
    if end <= onset:
        return np.nan
    return float(np.nansum(np.hypot(np.diff(x[onset : end + 1]), np.diff(y[onset : end + 1]))))


def player_clock(tracking, drill, fn, name):
    rows = [{"nfl_id": int(g.nfl_id.iloc[0]), name: fn(g)} for _, g in tracking[tracking.drill_name.eq(drill)].groupby("event_id")]
    return pd.DataFrame(rows).groupby("nfl_id")[name].mean().reset_index() if rows else pd.DataFrame(columns=["nfl_id", name])


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER")].copy()
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    dl = reg[reg.lined_up_position.astype(str).isin(DL_POS) & reg.pass_result.isna()].copy()
    dl["tackle_for_loss"] = as_bool(dl.tackle_for_loss).astype(float)
    keys = dl[["game_id", "play_id", "nfl_id", "tackle_for_loss"]].drop_duplicates()
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(run_snaps=("play_id", "size"), sunday_disp=("disp_1s", "mean"), tfl_rate=("tackle_for_loss", "mean"))
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    dl40 = left.merge(board, on="nfl_id")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.run_snaps >= 40)].copy()
    clocks = [
        ("PASS_RUSH_DRILL", time_to_5, "pass_rush_t5"),
        ("BODY_CONTROL_DRILL", disp_1s, "body_disp"),
        ("RUN_AND_CLUB_DRILL", disp_1s, "club_disp"),
    ]
    for drill, fn, name in clocks:
        dl40 = dl40.merge(player_clock(tracking, drill, fn, name), on="nfl_id", how="left")
    edge = dl40[dl40.nfl_position.isin(EDGE)]
    report = {"n": int(len(dl40)), "sunday_tfl": pair(dl40, "sunday_disp", "tfl_rate"), "forty_tfl": pair(dl40, "forty", "tfl_rate")}
    for _, _, name in clocks:
        report[name] = {
            "tfl": pair(dl40, name, "tfl_rate"),
            "sunday": pair(dl40, name, "sunday_disp"),
            "edge_tfl": pair(edge, name, "tfl_rate"),
            "years_tfl": {str(int(y)): pair(g, name, "tfl_rate", min_n=6) for y, g in dl40.groupby("draft_year")},
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
