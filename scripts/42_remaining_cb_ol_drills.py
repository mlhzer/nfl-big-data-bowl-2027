"""Pre-specified remaining CB and OL drill clocks with year and season holdouts.

Clocks are locked from drill structure before outcome links:
- W_DRILL and BOX_DRILL: time-to-5 is a late finish after the last plant, so the
  primary clock is 1-second recovery burst after the last plant.
- TERYL_AUSTIN_DRILL_1 and TERYL_AUSTIN_DRILL_2: recovery burst after the plant.
- SCREEN_DRILL: 2025 clips often skip the earlier plant, so the primary clock is
  onset-aligned time-to-5.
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
DB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}
OL_POS = {"T", "G", "C"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def plants(s: np.ndarray, min_drop: float = 1.0) -> list[int]:
    out = []
    started = False
    for i in range(2, len(s) - 2):
        if s[i] >= 2.0:
            started = True
        if not started:
            continue
        if s[i] <= s[i - 1] and s[i] <= s[i + 1] and s[i] <= s[i - 2] and s[i] <= s[i + 2]:
            left = float(np.nanmax(s[max(0, i - 8) : i + 1]))
            if left - s[i] >= min_drop:
                out.append(i)
    return out


def recovery_clocks(s: np.ndarray, plant_i: int | None) -> dict:
    if plant_i is None:
        return {"plant_speed": np.nan, "plant_time": np.nan, "recovery_1s": np.nan, "plant_drop": np.nan}
    rec_i = min(plant_i + 10, len(s) - 1)
    left = float(np.nanmax(s[max(0, plant_i - 8) : plant_i + 1]))
    return {
        "plant_speed": float(s[plant_i]),
        "plant_time": plant_i * 0.1,
        "recovery_1s": float(s[rec_i] - s[plant_i]),
        "plant_drop": float(left - s[plant_i]),
    }


def onset_time_to_5(s: np.ndarray) -> dict:
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    return {
        "onset_s": onset * 0.1,
        "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
        "peak_speed": float(np.nanmax(s)),
    }


def season_coverage() -> pd.DataFrame:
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
    return cov.groupby(["nfl_id", "season"]).agg(snaps=("play_id", "size"), coverage_epa=("epa", "mean")).reset_index()


def season_ol() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    pb = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    pb["sack"] = num(pb.sack_allowed).fillna(0)
    pb["pressure"] = pb.pressure_allowed.astype(str).str.lower().isin(["true", "1", "1.0"]).astype(float)
    return pb.groupby(["nfl_id", "season"]).agg(snaps=("play_id", "size"), sack_rate=("sack", "mean"), pressure_rate=("pressure", "mean")).reset_index()


def year_holdouts(board: pd.DataFrame, feat: str, y: str) -> dict:
    return {
        str(int(year)): pair(g, feat, y, min_n=6)
        for year, g in board.groupby("draft_year")
    }


def season_holdouts(board: pd.DataFrame, seasons: pd.DataFrame, feat: str, y: str) -> dict:
    merged = seasons.merge(board[["nfl_id", "draft_year", feat]], on="nfl_id")
    out = {}
    for (draft, seas), g in merged.groupby(["draft_year", "season"]):
        use = g[g.snaps >= 40]
        out[f"{int(draft)}_{int(seas)}"] = pair(use, feat, y, min_n=6)
    return out


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"]
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    ol = pd.read_csv(OUT / "ol_wave_players.csv")
    cov_seasons = season_coverage()
    ol_seasons = season_ol()

    report: dict = {"clock_lock": "structure_before_outcomes", "drills": {}}

    cb_drills = {
        "W_DRILL": "last_plant_recovery",
        "BOX_DRILL": "last_plant_recovery",
        "TERYL_AUSTIN_DRILL_1": "first_plant_recovery",
        "TERYL_AUSTIN_DRILL_2": "first_plant_recovery",
    }
    for drill, clock in cb_drills.items():
        sub = tracking[tracking.drill_name == drill]
        rows = []
        t5_after_last = []
        n_plants = []
        for event_id, g in sub.groupby("event_id"):
            d = g.sort_values("time")
            s = d.s.to_numpy(float)
            found = plants(s)
            plant_i = found[-1] if clock == "last_plant_recovery" and found else (found[0] if found else None)
            rec = recovery_clocks(s, plant_i)
            rec.update(onset_time_to_5(s))
            rec.update(
                {
                    "event_id": event_id,
                    "nfl_id": int(d.nfl_id.iloc[0]),
                    "draft_year": int(d.draft_year.iloc[0]),
                    "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
                    "n_plants": len(found),
                }
            )
            rows.append(rec)
            n_plants.append(len(found))
            if found and rec["time_to_5"] == rec["time_to_5"]:
                t5_after_last.append(rec["time_to_5"] + rec["onset_s"] >= found[-1] * 0.1)
        events = pd.DataFrame(rows)
        player = events.groupby("nfl_id")[["recovery_1s", "plant_speed", "plant_drop", "time_to_5", "peak_speed"]].mean().reset_index()
        board = cb.merge(player, on="nfl_id", how="inner")
        rel = []
        for _, g in events.sort_values("attempt").groupby("nfl_id"):
            if len(g) >= 2 and g.recovery_1s.notna().sum() >= 2:
                rel.append({"a": float(g.recovery_1s.iloc[0]), "b": float(g.recovery_1s.iloc[1])})
        report["drills"][drill] = {
            "primary": "recovery_1s",
            "n_events": int(len(events)),
            "n_cb": int(len(board)),
            "median_n_plants": float(np.median(n_plants)) if n_plants else None,
            "share_time_to_5_after_last_plant": float(np.mean(t5_after_last)) if t5_after_last else None,
            "career": {
                "recovery_epa": pair(board, "recovery_1s", "coverage_epa"),
                "t5_epa": pair(board, "time_to_5", "coverage_epa"),
                "peak_epa": pair(board, "peak_speed", "coverage_epa"),
                "recovery_forty": pair(board, "recovery_1s", "forty"),
                "peak_forty": pair(board, "peak_speed", "forty"),
                "recovery_pedal": pair(board, "recovery_1s", "time_to_5yds"),
            },
            "years": year_holdouts(board, "recovery_1s", "coverage_epa"),
            "season_links": season_holdouts(board, cov_seasons, "recovery_1s", "coverage_epa"),
            "attempt_reliability": pair(pd.DataFrame(rel), "a", "b") if rel else {"n": 0, "rho": None, "p": None},
            "iqr_by_year": {
                str(int(y)): float(g.recovery_1s.quantile(0.75) - g.recovery_1s.quantile(0.25))
                for y, g in board.groupby("draft_year")
            },
        }

    screen_rows = []
    screen = tracking[tracking.drill_name == "SCREEN_DRILL"]
    for event_id, g in screen.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        rec = onset_time_to_5(s)
        rec.update(
            {
                "event_id": event_id,
                "nfl_id": int(d.nfl_id.iloc[0]),
                "draft_year": int(d.draft_year.iloc[0]),
            }
        )
        screen_rows.append(rec)
    screen_events = pd.DataFrame(screen_rows)
    screen_player = screen_events.groupby("nfl_id")[["time_to_5", "peak_speed"]].mean().reset_index()
    ol_board = ol.merge(screen_player, on="nfl_id", how="inner")
    ol40 = ol_board[ol_board.pass_block_snaps.fillna(0) >= 40]
    report["drills"]["SCREEN_DRILL"] = {
        "primary": "time_to_5",
        "n_events": int(len(screen_events)),
        "n_ol40": int(len(ol40)),
        "median_time_to_5_by_year": {
            str(int(y)): float(g.time_to_5.median()) for y, g in screen_events.groupby("draft_year")
        },
        "career": {
            "t5_sack": pair(ol40, "time_to_5", "sack_rate"),
            "t5_pressure": pair(ol40, "time_to_5", "pressure_rate"),
            "t5_forty": pair(ol40, "time_to_5", "forty"),
            "peak_sack": pair(ol40, "peak_speed", "sack_rate"),
            "peak_forty": pair(ol40, "peak_speed", "forty"),
            "t5_wave_burst": pair(ol40, "time_to_5", "burst_1s"),
        },
        "years": year_holdouts(ol40, "time_to_5", "sack_rate"),
        "year_pressure": year_holdouts(ol40, "time_to_5", "pressure_rate"),
        "season_links": season_holdouts(ol40, ol_seasons, "time_to_5", "sack_rate"),
        "positions": {
            str(pos): pair(g, "time_to_5", "sack_rate", min_n=6) for pos, g in ol40.groupby("nfl_position")
        },
        "iqr_by_year": {
            str(int(y)): float(g.time_to_5.quantile(0.75) - g.time_to_5.quantile(0.25))
            for y, g in ol40.groupby("draft_year")
        },
    }

    with open(OUT / "remaining_cb_ol_drills_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
