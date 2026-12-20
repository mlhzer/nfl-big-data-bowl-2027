"""WR run-snap board with the Sunday clock locked before outcomes.

Run snaps are regular-season WR snaps with no pass result. Locked outcomes
are tackle-related rates only if present; otherwise yards are not used as a
player grade. Separation stays the WR primary.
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
WR_POS = {"WR", "SLOT_WR"}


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


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    wr = reg[reg.lined_up_position.astype(str).isin(WR_POS) & reg.pass_result.isna()].copy()
    wr["tackle"] = as_bool(wr.tackle).astype(float)
    keys = wr[["game_id", "play_id", "nfl_id", "tackle", "yards_gained"]].drop_duplicates()
    keys["yards_gained"] = num(keys.yards_gained)
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        tackle_rate=("tackle", "mean"),
        mean_yards=("yards_gained", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    wr20 = left.merge(outcomes[["nfl_id", "targets", "mean_sep"]], on="nfl_id", how="left").merge(board, on="nfl_id")
    wr20 = wr20[(wr20.combine_position == "WR") & (wr20.targets.fillna(0) >= 20) & (wr20.run_snaps >= 40)].copy()
    report = {
        "run_rows": int(len(merged)),
        "wr_n": int(len(wr20)),
        "disp_median": float(wr20.sunday_disp.median()) if len(wr20) else None,
        "sunday_sep": pair(wr20, "sunday_disp", "mean_sep"),
        "sunday_tackle": pair(wr20, "sunday_disp", "tackle_rate"),
        "sunday_yards": pair(wr20, "sunday_disp", "mean_yards"),
        "years_sep": {str(int(y)): pair(g, "sunday_disp", "mean_sep", min_n=6) for y, g in wr20.groupby("draft_year")},
        "years_yards": {str(int(y)): pair(g, "sunday_disp", "mean_yards", min_n=6) for y, g in wr20.groupby("draft_year")},
        "note": "mean_yards is a team-play outcome on WR run snaps, not a player grade.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
