"""Forty tracking reconstruction, 2025 flat-wheel recovery, and short-zone coverage sense.

Clocks locked from structure before outcome links:
- Forty: onset-aligned time to 40 yards from x/y path length, checked against the
  official forty. This is a measurement check, not a ranking claim.
- SHORT_ZONE_BREAK_FLAT_WHEEL: long 2025 clip with a late plant after the first
  peak, so the primary clock is 1-second recovery burst after that plant.
- Short-zone coverage: the drill is a drop, so coverage EPA is a football-sense
  check beside the already-reported rush links. Coverage snaps use the same
  assignment rule as the CB board.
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
RUSH_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def year_links(board, feat, y, min_n=6):
    return {str(int(year)): pair(g, feat, y, min_n=min_n) for year, g in board.groupby("draft_year")}


def forty_time(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    step = np.hypot(np.diff(x[onset:], prepend=x[onset]), np.diff(y[onset:], prepend=y[onset]))
    step[0] = 0
    dist = np.cumsum(step)
    t = None
    i40 = None
    for i in range(1, len(dist)):
        if dist[i] >= 40.0:
            prev = dist[i - 1]
            frac = 0.0 if dist[i] == prev else (40.0 - prev) / (dist[i] - prev)
            t = (i - 1 + frac) * 0.1
            i40 = i
            break
    restart = False
    if i40 is not None:
        restart = bool(np.any(s[onset : onset + i40 + 1] < 1.0))
    return {
        "nfl_id": int(d.nfl_id.iloc[0]),
        "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
        "track_forty": float(t) if t is not None else np.nan,
        "path_yd": float(dist[-1]) if len(dist) else np.nan,
        "peak": float(np.nanmax(s)),
        "draft_year": int(d.draft_year.iloc[0]),
        "restart": restart,
    }


def plants_after_first_peak(s: np.ndarray) -> int | None:
    hit = np.where(s >= 5.0)[0]
    if hit.size == 0:
        return None
    start = int(hit[0])
    window = s[start:]
    if len(window) < 6:
        return None
    # Lowest speed after the first 5 yd/s peak, requiring a real drop.
    rel = int(np.nanargmin(window))
    plant = start + rel
    left = float(np.nanmax(s[max(0, plant - 8) : plant + 1]))
    if left - s[plant] < 1.0:
        return None
    return plant


def recovery_events(tracking, drill):
    sub = tracking[(tracking.drill_name == drill) & (tracking.drill_type == "SKILL_DRILLS_DL")]
    rows = []
    for _, g in sub.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        plant = plants_after_first_peak(s)
        rec = np.nan
        drop = np.nan
        plant_t = np.nan
        if plant is not None:
            rec_i = min(plant + 10, len(s) - 1)
            rec = float(s[rec_i] - s[plant])
            drop = float(np.nanmax(s[max(0, plant - 8) : plant + 1]) - s[plant])
            plant_t = plant * 0.1
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "draft_year": int(d.draft_year.iloc[0]),
                "recovery_1s": rec,
                "plant_drop": drop,
                "plant_time": plant_t,
                "peak": float(np.nanmax(s)),
            }
        )
    events = pd.DataFrame(rows)
    player = events.groupby("nfl_id")[["recovery_1s", "plant_drop", "plant_time", "peak"]].mean().reset_index()
    return events, player


def coverage_board() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    cov = reg[
        reg.lined_up_position.astype(str).isin(RUSH_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ].copy()
    cov["epa"] = num(cov.expected_points_added)
    cov["completed"] = cov.pass_result.astype(str).eq("C").astype(float)
    return cov.groupby("nfl_id").agg(
        cov_pass_snaps=("play_id", "size"),
        coverage_epa=("epa", "mean"),
        completion_allowed=("completed", "mean"),
    ).reset_index()


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"]
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")

    forty_events = pd.DataFrame([forty_time(g) for _, g in tracking[tracking.drill_name == "FORTY_YARD_DASH"].groupby("event_id")])
    forty_player = forty_events.groupby("nfl_id")[["track_forty", "path_yd", "peak"]].mean().reset_index()
    forty_board = combine[["nfl_id", "forty", "draft_year", "combine_position"]].merge(forty_player, on="nfl_id", how="inner")
    forty_rel = []
    for _, g in forty_events.sort_values("attempt").groupby("nfl_id"):
        if len(g) >= 2 and g.track_forty.notna().sum() >= 2:
            forty_rel.append({"a": float(g.track_forty.iloc[0]), "b": float(g.track_forty.iloc[1])})
    miss = forty_events[forty_events.track_forty.isna()]
    report = {
        "forty": {
            "n_events": int(len(forty_events)),
            "n_players": int(forty_player.nfl_id.nunique()),
            "median_path_yd": float(forty_events.path_yd.median()),
            "share_reach_40": float(forty_events.track_forty.notna().mean()),
            "n_events_short_of_40": int(len(miss)),
            "median_shortfall_yd": float((40.0 - miss.path_yd).median()) if len(miss) else None,
            "short_events_by_year": {str(int(y)): int(n) for y, n in miss.groupby("draft_year").size().to_dict().items()},
            "track_vs_official": pair(forty_board, "track_forty", "forty", min_n=20),
            "median_abs_err": float((forty_board.track_forty - forty_board.forty).abs().median())
            if forty_board.track_forty.notna().any()
            else None,
            "median_bias": float((forty_board.track_forty - forty_board.forty).median())
            if forty_board.track_forty.notna().any()
            else None,
            "attempt_reliability": pair(pd.DataFrame(forty_rel), "a", "b") if forty_rel else {"n": 0, "rho": None, "p": None},
            "years": year_links(forty_board, "track_forty", "forty", min_n=20),
            "n_restart_events": int(forty_events.restart.sum()),
        }
    }

    events, player = recovery_events(tracking, "SHORT_ZONE_BREAK_FLAT_WHEEL")
    dl = outcomes[(outcomes.combine_position == "DL") & (outcomes.rush_snaps.fillna(0) >= 40) & (outcomes.draft_year == 2025)]
    board = dl.merge(player, on="nfl_id", how="inner")
    report["flat_wheel_2025"] = {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "plant_found_share": float(events.recovery_1s.notna().mean()) if len(events) else None,
        "median_plant_time": float(events.plant_time.median()) if events.plant_time.notna().any() else None,
        "median_duration_note": "locked as late-plant recovery because traces show a plant after the first peak",
        "n": int(len(board)),
        "recovery_get_off": pair(board, "recovery_1s", "mean_get_off", min_n=6),
        "recovery_pressure": pair(board, "recovery_1s", "pressure_rate_def", min_n=6),
        "recovery_forty": pair(board, "recovery_1s", "forty", min_n=6),
        "peak_forty": pair(board, "peak", "forty", min_n=6),
        "peak_get_off": pair(board, "peak", "mean_get_off", min_n=6),
    }

    # Coverage sense check for 2023-2024 SHORT_ZONE_BREAKS first-second displacement.
    sz = tracking[(tracking.drill_name == "SHORT_ZONE_BREAKS") & (tracking.drill_type == "SKILL_DRILLS_DL")]
    rows = []
    for _, g in sz.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        x = d.x.to_numpy(float)
        y = d.y.to_numpy(float)
        onset = 0
        hit = np.where(s >= 1.0)[0]
        if hit.size:
            onset = int(hit[0])
        end = min(onset + 10, len(s) - 1)
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan,
            }
        )
    sz_player = pd.DataFrame(rows).groupby("nfl_id").disp_1s.mean().reset_index()
    cov = coverage_board()
    cov_board = (
        outcomes[outcomes.combine_position == "DL"]
        .merge(sz_player, on="nfl_id")
        .merge(cov, on="nfl_id", how="left")
    )
    cov20 = cov_board[cov_board.cov_pass_snaps.fillna(0) >= 20]
    cov40 = cov_board[cov_board.cov_pass_snaps.fillna(0) >= 40]
    report["short_zone_coverage"] = {
        "n_dl_with_drill": int(len(cov_board)),
        "n_cov20": int(len(cov20)),
        "n_cov40": int(len(cov40)),
        "disp_epa_cov20": pair(cov20, "disp_1s", "coverage_epa"),
        "disp_completion_cov20": pair(cov20, "disp_1s", "completion_allowed"),
        "disp_epa_cov40": pair(cov40, "disp_1s", "coverage_epa"),
        "years_epa_cov20": year_links(cov20, "disp_1s", "coverage_epa"),
    }

    with open(OUT / "forty_flatwheel_coverage_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
