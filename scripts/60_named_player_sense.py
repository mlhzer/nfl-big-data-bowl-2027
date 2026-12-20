"""Named-player football-sense checks for the Sunday DL board and OL wave burst."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}


def names(df, cols, n=5):
    keep = [c for c in cols if c in df.columns]
    return df[keep].head(n).to_dict(orient="records")


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    rush = plays[
        (plays.season_type == "REG")
        & plays.player_get_off.notna()
        & plays.lined_up_position.astype(str).isin(DL_POS)
    ]
    sunday = (
        kin.merge(rush[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
        .groupby("nfl_id")
        .disp_1s.mean()
        .rename("sunday_disp")
        .reset_index()
    )
    dl = outcomes[(outcomes.combine_position == "DL") & (outcomes.rush_snaps.fillna(0) >= 40)].merge(sunday, on="nfl_id")
    dl = dl.dropna(subset=["sunday_disp", "mean_get_off"])
    fastest = dl.sort_values("sunday_disp", ascending=False)
    slowest = dl.sort_values("sunday_disp", ascending=True)
    getoff_best = dl.sort_values("mean_get_off", ascending=True)
    getoff_worst = dl.sort_values("mean_get_off", ascending=False)

    ol = pd.read_csv(OUT / "ol_wave_players.csv")
    ol40 = ol[ol.pass_block_snaps.fillna(0) >= 40].copy() if "pass_block_snaps" in ol.columns else ol
    burst_col = "burst_1s" if "burst_1s" in ol40.columns else "plant_burst_mean"
    sack_col = "sack_rate" if "sack_rate" in ol40.columns else None
    report = {
        "dl_fastest_sunday": names(fastest, ["display_name", "draft_year", "nfl_position", "sunday_disp", "mean_get_off", "pressure_rate_def"]),
        "dl_slowest_sunday": names(slowest, ["display_name", "draft_year", "nfl_position", "sunday_disp", "mean_get_off", "pressure_rate_def"]),
        "dl_best_get_off": names(getoff_best, ["display_name", "draft_year", "nfl_position", "sunday_disp", "mean_get_off"]),
        "dl_worst_get_off": names(getoff_worst, ["display_name", "draft_year", "nfl_position", "sunday_disp", "mean_get_off"]),
        "ol_burst_col": burst_col,
        "ol_columns": list(ol40.columns),
    }
    if sack_col and burst_col in ol40.columns:
        hi = ol40.sort_values(burst_col, ascending=False)
        lo = ol40.sort_values(burst_col, ascending=True)
        report["ol_highest_burst"] = names(hi, ["display_name", "draft_year", "nfl_position", burst_col, sack_col, "pressure_rate"])
        report["ol_lowest_burst"] = names(lo, ["display_name", "draft_year", "nfl_position", burst_col, sack_col, "pressure_rate"])

    with open(OUT / "named_player_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
