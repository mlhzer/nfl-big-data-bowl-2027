"""CB coverage EPA split by man and zone, clocks locked before outcomes.

Locked primary remains career coverage EPA vs CB 90-degree time-to-5.
Man and zone EPA are companion splits. Do not switch the primary after
seeing these rates.
"""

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
CB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}
T90 = "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def onset_t5(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    onset = 0
    hit = (s >= 1.0).nonzero()[0]
    if hit.size:
        onset = int(hit[0])
    t5 = (s[onset:] >= 5.0).nonzero()[0]
    return float(t5[0] * 0.1) if t5.size else float("nan")


def coverage_board(reg: pd.DataFrame, mask) -> pd.DataFrame:
    cov = reg[
        reg.lined_up_position.astype(str).isin(CB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
        & mask
    ].copy()
    cov["expected_points_added"] = num(cov.expected_points_added)
    return cov.groupby("nfl_id").agg(snaps=("play_id", "size"), epa=("expected_points_added", "mean"))


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_name.eq(T90)].copy()
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    man_zone = reg.team_coverage_man_zone.astype(str).str.upper()
    print_vals = sorted(man_zone.dropna().unique().tolist())
    man = coverage_board(reg, man_zone.eq("MAN_COVERAGE") | man_zone.eq("MAN"))
    zone = coverage_board(reg, man_zone.eq("ZONE_COVERAGE") | man_zone.eq("ZONE"))
    rows = [{"nfl_id": int(g.nfl_id.iloc[0]), "t90": onset_t5(g)} for _, g in tracking.groupby("event_id")]
    t90 = pd.DataFrame(rows).groupby("nfl_id").t90.mean().reset_index()
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left").merge(t90, on="nfl_id", how="left")
    # Career coverage snap count from the locked CB board definition, without man/zone.
    career = coverage_board(reg, pd.Series(True, index=reg.index))
    cb = left.merge(career.rename(columns={"snaps": "cov_pass_snaps", "epa": "coverage_epa"}), on="nfl_id", how="left")
    cb40 = cb[cb.nfl_position.eq("CB") & (cb.cov_pass_snaps.fillna(0) >= 40)].copy()
    cb40 = cb40.merge(man.rename(columns={"snaps": "man_snaps", "epa": "man_epa"}), on="nfl_id", how="left")
    cb40 = cb40.merge(zone.rename(columns={"snaps": "zone_snaps", "epa": "zone_epa"}), on="nfl_id", how="left")
    man20 = cb40[cb40.man_snaps.fillna(0) >= 20]
    zone20 = cb40[cb40.zone_snaps.fillna(0) >= 20]
    report = {
        "man_zone_values": print_vals,
        "cb40_n": int(len(cb40)),
        "career_t90_epa": pair(cb40, "t90", "coverage_epa"),
        "man20_n": int(len(man20)),
        "zone20_n": int(len(zone20)),
        "t90_man_epa": pair(man20, "t90", "man_epa"),
        "t90_zone_epa": pair(zone20, "t90", "zone_epa"),
        "years_man": {str(int(y)): pair(g, "t90", "man_epa", min_n=6) for y, g in man20.groupby("draft_year")},
        "years_zone": {str(int(y)): pair(g, "t90", "zone_epa", min_n=6) for y, g in zone20.groupby("draft_year")},
        "forty_man": pair(man20, "forty", "man_epa"),
        "forty_zone": pair(zone20, "forty", "zone_epa"),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
