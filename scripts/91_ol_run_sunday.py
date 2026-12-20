"""Sunday translation of the OL run-snap board.

Locked Sunday clock is first-second displacement after snap on run snaps.
Run outcomes stay the team-play rates locked in the Combine run board.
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
OL_POS = {"T", "G", "C"}
WAVE = "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"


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


def wave_burst(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    if len(s) <= 10:
        return np.nan
    gain = s[10:] - s[:-10]
    return float(np.nanmax(gain)) if np.isfinite(gain).any() else np.nan


def year_links(df, feat, y) -> dict:
    return {str(int(year)): pair(g, feat, y, min_n=6) for year, g in df.groupby("draft_year")}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_name.eq(WAVE)].copy()

    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    ol = reg[reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    run = ol[ol.pass_result.isna() & ol.pressure_allowed.isna()].copy()
    run["yards_gained"] = num(run.yards_gained)
    keys = run[["game_id", "play_id", "nfl_id", "season", "team_abbr", "yards_gained"]].drop_duplicates()
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    sunday = merged.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        success_rate=("yards_gained", lambda s: float((s >= 4).mean())),
        stuff_rate=("yards_gained", lambda s: float((s <= 0).mean())),
        mean_yards=("yards_gained", "mean"),
    )
    team = (
        merged.groupby(["season", "team_abbr"])
        .yards_gained.apply(lambda s: float((s >= 4).mean()))
        .rename("team_success")
        .reset_index()
    )
    player_team = (
        merged.groupby(["nfl_id", "season", "team_abbr"])
        .yards_gained.apply(lambda s: float((s >= 4).mean()))
        .rename("player_success")
        .reset_index()
        .merge(team, on=["season", "team_abbr"])
    )
    player_team["adj_success"] = player_team.player_success - player_team.team_success
    adj = player_team.groupby("nfl_id").adj_success.mean().reset_index()

    rows = [{"nfl_id": int(g.nfl_id.iloc[0]), "wave_burst": wave_burst(g)} for _, g in tracking.groupby("event_id")]
    burst = pd.DataFrame(rows).groupby("nfl_id").wave_burst.mean().reset_index()
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    board = left.merge(sunday, on="nfl_id").merge(burst, on="nfl_id", how="left").merge(adj, on="nfl_id", how="left")
    board = board[(board.combine_position == "OL") & (board.run_snaps >= 40)].copy()

    play_level = pair(merged, "disp_1s", "yards_gained", min_n=20)
    report = {
        "ol40_n": int(len(board)),
        "play_disp_yards": play_level,
        "sunday_success": pair(board, "sunday_disp", "success_rate"),
        "sunday_stuff": pair(board, "sunday_disp", "stuff_rate"),
        "sunday_yards": pair(board, "sunday_disp", "mean_yards"),
        "sunday_adj_success": pair(board, "sunday_disp", "adj_success"),
        "sunday_forty": pair(board, "sunday_disp", "forty"),
        "wave_sunday": pair(board, "wave_burst", "sunday_disp"),
        "years_sunday_success": year_links(board, "sunday_disp", "success_rate"),
        "years_wave_sunday": year_links(board, "wave_burst", "sunday_disp"),
        "positions_sunday_success": {
            str(name): pair(g, "sunday_disp", "success_rate", min_n=8) for name, g in board.groupby("nfl_position")
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
