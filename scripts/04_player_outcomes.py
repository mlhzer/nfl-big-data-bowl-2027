"""Regular-season player outcome tables by position role."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"])


def main() -> None:
    plays = pd.read_parquet(PROCESSED / "player_play.parquet")
    games = pd.read_parquet(PROCESSED / "games.parquet")
    players = pd.read_parquet(PROCESSED / "players.parquet")
    career = pd.read_parquet(PROCESSED / "player_career_successes.parquet")
    combine = pd.read_parquet(PROCESSED / "combine_results.parquet")

    plays = plays.merge(games[["game_id", "season", "season_type", "week"]], on="game_id", how="left")
    num_cols = [
        "rec_yards",
        "rush_yards",
        "yards_after_catch",
        "separation_at_pass_forward",
        "cushion",
        "expected_points_added",
        "sack_allowed",
        "peak_pressure_probability_allowed",
        "time_to_pressure_allowed",
        "dropback_duration",
        "player_get_off",
        "sack",
        "tackle",
        "time_to_pressure",
        "time_to_qb_hurry",
        "quick_pressure",
    ]
    for c in num_cols:
        if c in plays.columns:
            plays[c] = pd.to_numeric(plays[c], errors="coerce")

    reg = plays[plays["season_type"] == "REG"].copy()
    print("REG snaps", len(reg), "players", reg.nfl_id.nunique())

    rec_pos = {"WR", "SLOT_WR", "TE", "RB"}
    rec = reg[as_bool(reg["target"]) & reg["lined_up_position"].astype(str).isin(rec_pos)].copy()
    rec["caught"] = rec["pass_result"].astype(str).eq("C").astype(float)
    wr = rec.groupby("nfl_id").agg(
        targets=("play_id", "size"),
        catch_rate=("caught", "mean"),
        rec_yards=("rec_yards", "sum"),
        yds_per_target=("rec_yards", "mean"),
        mean_sep=("separation_at_pass_forward", "mean"),
        mean_yac=("yards_after_catch", "mean"),
        mean_cushion=("cushion", "mean"),
        target_epa=("expected_points_added", "mean"),
    )
    # Route family outcomes: breaking routes vs vertical.
    rec["break_route"] = rec["route_ran"].isin(["OUT", "IN", "SLANT", "HITCH", "CORNER", "POST", "CROSS"])
    br = rec[rec["break_route"]].groupby("nfl_id").agg(
        break_targets=("play_id", "size"),
        break_mean_sep=("separation_at_pass_forward", "mean"),
        break_catch_rate=("caught", "mean"),
        break_epa=("expected_points_added", "mean"),
    )
    wr = wr.join(br, how="left")

    routes = (
        reg[reg["route_ran"].notna() & reg["lined_up_position"].astype(str).isin(rec_pos | {"TE"})]
        .groupby("nfl_id")
        .agg(routes_run=("play_id", "size"), route_mean_sep=("separation_at_pass_forward", "mean"))
    )

    ol_pos = {"T", "G", "C", "EXTRA_OL"}
    ol_snaps = reg[
        reg["pressure_allowed"].notna() & reg["lined_up_position"].astype(str).isin(ol_pos)
    ].copy()
    ol_snaps["pressure"] = as_bool(ol_snaps["pressure_allowed"])
    ol = ol_snaps.groupby("nfl_id").agg(
        pass_block_snaps=("play_id", "size"),
        pressure_rate=("pressure", "mean"),
        sack_rate=("sack_allowed", "mean"),
        mean_peak_pressure_prob=("peak_pressure_probability_allowed", "mean"),
        mean_time_to_pressure_allowed=("time_to_pressure_allowed", "mean"),
        mean_dropback=("dropback_duration", "mean"),
    )

    rush_pos = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
    rush = reg[reg["player_get_off"].notna() & reg["lined_up_position"].astype(str).isin(rush_pos)].copy()
    rush["got_pressure"] = rush["time_to_pressure"].notna() | rush["sack"].fillna(0).gt(0)
    rush["quick"] = rush["quick_pressure"].fillna(0).gt(0)
    dl = rush.groupby("nfl_id").agg(
        rush_snaps=("play_id", "size"),
        mean_get_off=("player_get_off", "mean"),
        pressure_rate_def=("got_pressure", "mean"),
        quick_pressure_rate=("quick", "mean"),
        sack_rate_def=("sack", "mean"),
        mean_time_to_pressure=("time_to_pressure", "mean"),
        mean_time_to_hurry=("time_to_qb_hurry", "mean"),
    )

    db_pos = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}
    cov = reg[
        reg["lined_up_position"].astype(str).isin(db_pos)
        & reg["coverage_assignment"].notna()
        & (reg["coverage_assignment"].astype(str) != "NO_ASSIGNMENT")
    ].copy()
    db = cov.groupby("nfl_id").agg(
        coverage_snaps=("play_id", "size"),
        man_rate=("coverage_assignment", lambda s: (s.astype(str) == "MAN").mean()),
        def_epa=("expected_points_added", "mean"),
        tackle_rate=("tackle", "mean"),
    )

    usage = reg.groupby("nfl_id").agg(
        reg_snaps=("play_id", "size"),
        reg_games=("game_id", "nunique"),
        mean_epa=("expected_points_added", "mean"),
    )

    out = players.merge(combine[["nfl_id", "combine_position", "forty", "ten_yd_split", "three_cone", "short_shuttle", "combine_weight", "combine_height", "ngs_athleticism_score"]], on="nfl_id", how="left")
    out = out.merge(career, on="nfl_id", how="left")
    for table in [usage, wr, routes, ol, dl, db]:
        out = out.merge(table, on="nfl_id", how="left")

    out.to_parquet(OUT / "player_outcomes.parquet", index=False)
    print(out.shape)
    print("wrote", OUT / "player_outcomes.parquet")
    print(out[["targets", "pass_block_snaps", "rush_snaps", "coverage_snaps", "reg_snaps"]].describe().T)


if __name__ == "__main__":
    main()
