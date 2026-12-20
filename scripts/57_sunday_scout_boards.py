"""Sunday tracking scout boards with role-filtered snaps and year splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
EDGE_POS = {"EDGE"}
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
OL_POS = {"T", "G", "C"}
CB_POS = {"CB", "SLOT_CB"}
WR_POS = {"WR", "SLOT_WR"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def year_links(board, feat, y):
    return {str(int(year)): pair(g, feat, y, min_n=6) for year, g in board.groupby("draft_year")}


def role_sunday(kin, plays, mask, feat="disp_1s"):
    sub = plays.loc[mask, ["game_id", "play_id", "nfl_id"]]
    merged = kin.merge(sub, on=["game_id", "play_id", "nfl_id"])
    career = merged.groupby("nfl_id").agg(sunday_plays=("play_id", "size"), sunday_disp=("disp_1s", "mean"), sunday_peak=("peak_speed", "mean")).reset_index()
    season = merged.groupby(["nfl_id", "season"]).agg(snaps=("play_id", "size"), sunday_disp=("disp_1s", "mean")).reset_index()
    return career, season


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    for c in ["player_get_off", "sack_allowed", "sack", "time_to_pressure", "expected_points_added", "separation_at_pass_forward"]:
        if c in reg.columns:
            reg[c] = num(reg[c])

    report = {}

    rush = reg.player_get_off.notna() & reg.lined_up_position.astype(str).isin(DL_POS)
    rush_car, rush_season = role_sunday(kin, reg, rush)
    dl = outcomes[(outcomes.combine_position == "DL") & (outcomes.rush_snaps.fillna(0) >= 40)].merge(rush_car, on="nfl_id")
    # Locked EDGE Sunday board: nfl_position DE/OLB and >=40 rush snaps.
    edge_board = dl[dl.nfl_position.isin(["DE", "OLB"])].copy()
    report["edge"] = {
        "n": int(len(edge_board)),
        "disp_get_off": pair(edge_board, "sunday_disp", "mean_get_off"),
        "disp_quick_pressure": pair(edge_board, "sunday_disp", "quick_pressure_rate"),
        "disp_pressure": pair(edge_board, "sunday_disp", "pressure_rate_def"),
        "years_get_off": year_links(edge_board, "sunday_disp", "mean_get_off"),
        "years_quick_pressure": year_links(edge_board, "sunday_disp", "quick_pressure_rate"),
    }
    report["dl"] = {
        "n": int(len(dl)),
        "disp_get_off": pair(dl, "sunday_disp", "mean_get_off"),
        "disp_pressure": pair(dl, "sunday_disp", "pressure_rate_def"),
        "years_get_off": year_links(dl, "sunday_disp", "mean_get_off"),
        "years_pressure": year_links(dl, "sunday_disp", "pressure_rate_def"),
    }

    ol_mask = reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)
    ol_car, _ = role_sunday(kin, reg, ol_mask)
    ol = outcomes[(outcomes.combine_position == "OL") & (outcomes.pass_block_snaps.fillna(0) >= 40)].merge(ol_car, on="nfl_id")
    report["ol"] = {
        "n": int(len(ol)),
        "disp_sack": pair(ol, "sunday_disp", "sack_rate"),
        "disp_pressure": pair(ol, "sunday_disp", "pressure_rate"),
        "years_sack": year_links(ol, "sunday_disp", "sack_rate"),
        "years_pressure": year_links(ol, "sunday_disp", "pressure_rate"),
    }

    cov_mask = (
        reg.lined_up_position.astype(str).isin(CB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    )
    cov_car, cov_season = role_sunday(kin, reg, cov_mask)
    cb = pd.read_csv(OUT / "cb_transition_players.csv").merge(cov_car, on="nfl_id")
    report["cb"] = {
        "n": int(len(cb)),
        "disp_epa": pair(cb, "sunday_disp", "coverage_epa"),
        "disp_completion": pair(cb, "sunday_disp", "completion_allowed"),
        "years_epa": year_links(cb, "sunday_disp", "coverage_epa"),
    }
    # Season EPA for the 2024 class, matching the Combine year-2 diagnosis.
    cov = reg.loc[cov_mask, ["nfl_id", "season", "expected_points_added"]].copy()
    season_epa = cov.groupby(["nfl_id", "season"]).expected_points_added.mean().rename("coverage_epa").reset_index()
    season_cb = cov_season.merge(season_epa, on=["nfl_id", "season"]).merge(cb[["nfl_id", "draft_year"]], on="nfl_id")
    season_cb = season_cb[season_cb.snaps >= 40]
    report["cb_season"] = {
        f"{int(d)}_{int(s)}": pair(g, "sunday_disp", "coverage_epa", min_n=6)
        for (d, s), g in season_cb.groupby(["draft_year", "season"])
    }

    rec_mask = reg.lined_up_position.astype(str).isin(WR_POS) & reg.separation_at_pass_forward.notna()
    wr_car, _ = role_sunday(kin, reg, rec_mask)
    wr = outcomes[(outcomes.combine_position == "WR") & (outcomes.targets.fillna(0) >= 20)].merge(wr_car, on="nfl_id")
    report["wr"] = {
        "n": int(len(wr)),
        "peak_sep": pair(wr, "sunday_peak", "mean_sep"),
        "disp_sep": pair(wr, "sunday_disp", "mean_sep"),
        "years_peak_sep": year_links(wr, "sunday_peak", "mean_sep"),
        "years_disp_sep": year_links(wr, "sunday_disp", "mean_sep"),
    }

    with open(OUT / "sunday_scout_boards_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
