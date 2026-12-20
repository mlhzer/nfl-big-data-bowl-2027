"""Follow-up diagnosis: 2023 OL rookie pressure, 2024 CB rookie EPA, 2023 CB clocks."""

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
OL_POS = {"T", "G", "C", "EXTRA_OL"}
DB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def iqr(s):
    x = num(s).dropna()
    if len(x) < 4:
        return None
    return float(x.quantile(0.75) - x.quantile(0.25))


def ol_rookie() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"]
    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    ol["pressure"] = as_bool(ol.pressure_allowed).astype(float)
    ol["sack_allowed"] = num(ol.sack_allowed)
    season = ol.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"),
        sack_rate=("sack_allowed", "mean"),
        pressure_rate=("pressure", "mean"),
    ).reset_index()
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    base = wave.merge(players[["nfl_id", "display_name", "nfl_position"]], on="nfl_id")
    m = season.merge(base, on="nfl_id")
    return m[(m.season == m.draft_year) & (m.snaps >= 40)].copy()


def cb_season() -> pd.DataFrame:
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
    cov["complete"] = cov.pass_result.astype(str).eq("C").astype(float)
    cov["slot"] = cov.lined_up_position.astype(str).eq("SLOT_CB").astype(float)
    return cov.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"),
        coverage_epa=("epa", "mean"),
        completion_allowed=("complete", "mean"),
        slot_share=("slot", "mean"),
    ).reset_index()


def pedal_attempts() -> pd.DataFrame:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION")
    ]
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    ev = events[events.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"][
        ["event_id", "nfl_id", "attempt", "time_to_5yds", "draft_year"]
    ].copy()
    rows = []
    for event_id, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        t = np.arange(len(s)) * 0.1
        rows.append(
            {
                "event_id": event_id,
                "speed_2_0": float(np.interp(2.0, t, s)) if t[-1] >= 2.0 else np.nan,
            }
        )
    speeds = pd.DataFrame(rows)
    out = ev.merge(speeds, on="event_id", how="left")
    out["attempt"] = num(out.attempt)
    out["time_to_5yds"] = num(out.time_to_5yds)
    return out


def attempt_pairs(df, col):
    rows = []
    for nfl_id, g in df.groupby("nfl_id"):
        g = g.sort_values("attempt")
        vals = num(g[col]).dropna().to_numpy()
        if len(vals) >= 2:
            rows.append({"nfl_id": int(nfl_id), "a": float(vals[0]), "b": float(vals[1]), "absdiff": float(abs(vals[0] - vals[1]))})
    return pd.DataFrame(rows)


def main() -> None:
    report = {}

    rook = ol_rookie()
    y23 = rook[rook.draft_year == 2023]
    report["ol_2023_rookie"] = {
        "n": int(len(y23)),
        "burst_pressure": pair(y23, "burst_1s", "pressure_rate"),
        "burst_sack": pair(y23, "burst_1s", "sack_rate"),
        "pressure_sack": pair(y23, "pressure_rate", "sack_rate"),
        "pressure_iqr": iqr(y23.pressure_rate),
        "sack_iqr": iqr(y23.sack_rate),
        "by_position": {
            str(pos): {
                "pressure": pair(g, "burst_1s", "pressure_rate", min_n=6),
                "sack": pair(g, "burst_1s", "sack_rate", min_n=6),
            }
            for pos, g in y23.groupby("nfl_position")
        },
    }

    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    seasons = cb_season()
    y24 = cb[cb.draft_year == 2024][["nfl_id", "time_to_5yds", "display_name"]]
    s24 = y24.merge(seasons[seasons.season == 2024], on="nfl_id")
    s25 = y24.merge(seasons[seasons.season == 2025], on="nfl_id")
    u24 = s24[s24.snaps >= 40]
    u25 = s25[s25.snaps >= 40]
    report["cb_2024_rookie"] = {
        "epa_iqr_2024": iqr(u24.coverage_epa),
        "epa_iqr_2025": iqr(u25.coverage_epa),
        "t5_comp_2024": pair(u24, "time_to_5yds", "completion_allowed"),
        "t5_slot_2024": pair(u24, "time_to_5yds", "slot_share"),
        "outside_2024": pair(u24[u24.slot_share < 0.5], "time_to_5yds", "coverage_epa", min_n=6),
        "outside_2025": pair(u25[u25.slot_share < 0.5], "time_to_5yds", "coverage_epa", min_n=6),
        "n_slot_2024": int((u24.slot_share >= 0.5).sum()),
        "n_outside_2024": int((u24.slot_share < 0.5).sum()),
    }

    attempts = pedal_attempts()
    cb_ids = set(cb.nfl_id)
    attempts = attempts[attempts.nfl_id.isin(cb_ids)].merge(cb[["nfl_id", "draft_year", "coverage_epa", "cov_pass_snaps"]], on="nfl_id", suffixes=("", "_cb"))
    if "draft_year_cb" in attempts.columns:
        attempts["draft_year"] = attempts["draft_year"].fillna(attempts["draft_year_cb"])

    rel = {}
    for year, g in attempts.groupby("draft_year"):
        t5 = attempt_pairs(g, "time_to_5yds")
        sp = attempt_pairs(g, "speed_2_0")
        rel[str(int(year))] = {
            "t5": pair(t5, "a", "b", min_n=6),
            "speed_2_0": pair(sp, "a", "b", min_n=6),
            "t5_median_absdiff": float(t5.absdiff.median()) if len(t5) else None,
            "speed_median_absdiff": float(sp.absdiff.median()) if len(sp) else None,
            "speed_iqr_mean": iqr(g.groupby("nfl_id").speed_2_0.mean()),
        }
    report["cb_attempt_reliability"] = rel

    # Detector robustness on 2023 career EPA: first, second, mean, min, max. Not a rescue menu.
    y23a = attempts[attempts.draft_year == 2023]
    clocks = {}
    for name, how in [
        ("first", lambda g: g.sort_values("attempt").time_to_5yds.iloc[0]),
        ("second", lambda g: g.sort_values("attempt").time_to_5yds.iloc[1] if len(g) >= 2 else np.nan),
        ("mean", lambda g: g.time_to_5yds.mean()),
        ("min", lambda g: g.time_to_5yds.min()),
        ("max", lambda g: g.time_to_5yds.max()),
        ("speed_2_0_mean", lambda g: g.speed_2_0.mean()),
    ]:
        board = y23a.groupby("nfl_id").apply(how, include_groups=False).rename("clock").reset_index()
        board = board.merge(cb[["nfl_id", "coverage_epa", "cov_pass_snaps"]], on="nfl_id")
        board = board[board.cov_pass_snaps >= 40]
        clocks[name] = pair(board, "clock", "coverage_epa", min_n=6)
    report["cb_2023_clock_variants"] = clocks

    # 2024 class speed_2_0 vs season EPA, same snap rule.
    speed_mean = attempts.groupby("nfl_id").speed_2_0.mean().rename("speed_2_0").reset_index()
    y24s = y24.merge(speed_mean, on="nfl_id")
    u24s = y24s.merge(seasons[seasons.season == 2024], on="nfl_id")
    u24s = u24s[u24s.snaps >= 40]
    u25s = y24s.merge(seasons[seasons.season == 2025], on="nfl_id")
    u25s = u25s[u25s.snaps >= 40]
    report["cb_2024_speed_season"] = {
        "speed_epa_2024": pair(u24s, "speed_2_0", "coverage_epa"),
        "speed_epa_2025": pair(u25s, "speed_2_0", "coverage_epa"),
    }

    with open(OUT / "followup_holdout_diagnosis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
