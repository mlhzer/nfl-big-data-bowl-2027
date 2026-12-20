"""TE run-snap census and locked Sunday clocks.

Run snaps are regular-season TE snaps with no pass result. Samples stay
unranked unless the ≥40 board is large enough for year checks.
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
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    wr_run = reg[reg.lined_up_position.astype(str).isin(["WR", "SLOT_WR"]) & reg.pass_result.isna()]
    te = reg[reg.lined_up_position.astype(str).eq("TE") & reg.pass_result.isna()].copy()
    te["tackle"] = as_bool(te.tackle).astype(float)
    keys = te[["game_id", "play_id", "nfl_id", "tackle", "yards_gained"]].drop_duplicates()
    keys["yards_gained"] = num(keys.yards_gained)
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        tackle_rate=("tackle", "mean"),
        mean_yards=("yards_gained", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    te40 = left.merge(board, on="nfl_id")
    te40 = te40[(te40.combine_position == "TE") & (te40.run_snaps >= 40)].copy()
    report = {
        "wr_run_rows": int(len(wr_run)),
        "te_run_rows": int(len(merged)),
        "te40_n": int(len(te40)),
        "year_counts": {str(int(y)): int(n) for y, n in te40.draft_year.value_counts().sort_index().items()} if len(te40) else {},
        "sunday_tackle": pair(te40, "sunday_disp", "tackle_rate"),
        "sunday_yards": pair(te40, "sunday_disp", "mean_yards"),
        "years_yards": {str(int(y)): pair(g, "sunday_disp", "mean_yards", min_n=6) for y, g in te40.groupby("draft_year")} if len(te40) else {},
        "note": "WR/SLOT_WR run snaps with missing pass_result are too few for a board. TE mean_yards is a team-play outcome.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
