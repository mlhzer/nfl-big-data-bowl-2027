"""Remaining safety, WR, TE, and DL drill holdouts with clocks locked from structure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402
from importlib.machinery import SourceFileLoader

skill = SourceFileLoader("skill16", str(ROOT / "scripts" / "16_prespecified_skill.py")).load_module()

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}
S_POS = {"FS", "SS"}
TE_POS = {"TE"}
DL_POS = {"DE", "DT", "NT", "OLB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def onset_clocks(g: pd.DataFrame) -> dict:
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
        "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan,
        "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "peak_speed": float(np.nanmax(s)),
        "duration_s": (len(s) - 1) * 0.1,
    }


def year_links(board, feat, y):
    return {str(int(year)): pair(g, feat, y, min_n=6) for year, g in board.groupby("draft_year")}


def coverage_board() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    cov = reg[
        reg.lined_up_position.astype(str).isin(DB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ].copy()
    cov["epa"] = num(cov.expected_points_added)
    career = cov.groupby("nfl_id").agg(cov_pass_snaps=("play_id", "size"), coverage_epa=("epa", "mean")).reset_index()
    return career


def extract_onset(tracking, drill):
    rows = []
    sub = tracking[tracking.drill_name == drill]
    for _, g in sub.groupby("event_id"):
        rec = onset_clocks(g)
        rec["nfl_id"] = int(g.nfl_id.iloc[0])
        rec["draft_year"] = int(g.draft_year.iloc[0])
        rec["attempt"] = int(pd.to_numeric(g.attempt.iloc[0], errors="coerce") or 1)
        rows.append(rec)
    events = pd.DataFrame(rows)
    player = events.groupby("nfl_id")[["disp_1s", "time_to_5", "peak_speed", "duration_s"]].mean().reset_index()
    return events, player


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"]
    players = pd.read_parquet(PROC / "players.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    cov = coverage_board()

    report: dict = {}

    # Safeties: same coverage definition, nfl_position FS/SS, >=40 coverage pass snaps.
    safeties = players[players.nfl_position.isin(S_POS)][["nfl_id", "display_name", "draft_year", "nfl_position"]]
    safeties = safeties.merge(cov, on="nfl_id", how="left")
    safeties = safeties.merge(combine[["nfl_id", "forty"]], on="nfl_id", how="left")
    safeties = safeties[safeties.cov_pass_snaps.fillna(0) >= 40]
    t45 = events[events.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"].groupby("nfl_id").time_to_5yds.mean().rename("t45")
    t90 = events[events.drill_name == "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"].groupby("nfl_id").time_to_5yds.mean().rename("t90")
    sboard = safeties.merge(t45, on="nfl_id", how="left").merge(t90, on="nfl_id", how="left")
    report["safeties"] = {
        "n": int(len(sboard)),
        "t45_epa": pair(sboard, "t45", "coverage_epa"),
        "t90_epa": pair(sboard, "t90", "coverage_epa"),
        "t45_forty": pair(sboard, "t45", "forty"),
        "years_t45": year_links(sboard, "t45", "coverage_epa"),
        "years_t90": year_links(sboard, "t90", "coverage_epa"),
    }

    # Remaining WR break routes: locked stem-plant speed_drop vs break separation.
    wr = outcomes[outcomes.combine_position == "WR"].copy()
    wr_break = wr[wr.break_targets.fillna(0) >= 12]
    wr_report = {}
    for drill in [
        "DAGGER_ROUTE_LEFT",
        "POST_CORNER_ROUTE_RIGHT",
        "SPEED_OUT_ROUTE_LEFT",
        "SLOT_STRIKE_ROUTE_LEFT",
        "SLOT_SAIL_ROUTE_RIGHT",
        "RED_ZONE_FADE_RIGHT",
    ]:
        feats = skill.extract(tracking, drill, skill.wr_break_features)
        board = wr_break.merge(feats, on="nfl_id", how="inner")
        wr_report[drill] = {
            "n": int(len(board)),
            "median_break_s": float(board.break_s.median()) if len(board) else None,
            "median_speed_drop": float(board.speed_drop.median()) if len(board) else None,
            "drop_break_sep": pair(board, "speed_drop", "break_mean_sep"),
            "brake_break_sep": pair(board, "brake_peak", "break_mean_sep"),
            "years": year_links(board, "speed_drop", "break_mean_sep"),
            "drop_forty": pair(board, "speed_drop", "forty"),
        }
    go = skill.extract(tracking, "GO_ROUTE_RIGHT", skill.wr_break_features)
    go_board = wr[wr.targets.fillna(0) >= 20].merge(go, on="nfl_id", how="inner")
    wr_report["GO_ROUTE_RIGHT"] = {
        "n": int(len(go_board)),
        "peak_sep": pair(go_board, "post_peak", "mean_sep"),
        "stem_sep": pair(go_board, "stem_peak", "mean_sep"),
        "peak_forty": pair(go_board, "post_peak", "forty"),
        "years_peak_sep": year_links(go_board, "post_peak", "mean_sep"),
    }
    report["wr"] = wr_report

    # TE block explosion: short first-step clip.
    te_events, te_player = extract_onset(tracking, "BLOCK_EXPLOSION")
    te = outcomes[outcomes.combine_position == "TE"].merge(te_player, on="nfl_id", how="inner")
    report["te_block_explosion"] = {
        "n_events": int(len(te_events)),
        "median_duration_s": float(te_events.duration_s.median()),
        "median_peak": float(te_events.peak_speed.median()),
        "pass_block_note": "TE pass-block snaps with pressure_allowed are too rare for a >=40 ranking",
        "targets20_disp_sep": pair(te[te.targets.fillna(0) >= 20], "disp_1s", "mean_sep"),
        "targets20_peak_sep": pair(te[te.targets.fillna(0) >= 20], "peak_speed", "mean_sep"),
        "years_disp_sep": year_links(te[te.targets.fillna(0) >= 20], "disp_1s", "mean_sep"),
    }

    # DL remaining drills vs get-off and pressure.
    dl = outcomes[outcomes.combine_position == "DL"]
    dl40 = dl[dl.rush_snaps.fillna(0) >= 40]
    dl_report = {}
    for drill, feat in [("BODY_CONTROL_DRILL", "disp_1s"), ("FOUR_BAG_AGILITY_DRILL", "peak_speed"), ("RUN_AND_CLUB_DRILL", "disp_1s")]:
        ev, player = extract_onset(tracking, drill)
        board = dl40.merge(player, on="nfl_id", how="inner")
        dl_report[drill] = {
            "n_events": int(len(ev)),
            "median_duration_s": float(ev.duration_s.median()),
            "median_time_to_5": float(ev.time_to_5.median()),
            "n": int(len(board)),
            "primary": feat,
            "feat_get_off": pair(board, feat, "mean_get_off"),
            "feat_quick_pressure": pair(board, feat, "quick_pressure_rate"),
            "feat_pressure": pair(board, feat, "pressure_rate_def"),
            "feat_forty": pair(board, feat, "forty"),
            "t5_get_off": pair(board, "time_to_5", "mean_get_off"),
            "years_get_off": year_links(board, feat, "mean_get_off"),
            "years_pressure": year_links(board, feat, "pressure_rate_def"),
        }
    report["dl"] = dl_report

    with open(OUT / "safety_wr_te_dl_remaining_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
