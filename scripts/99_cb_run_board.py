"""CB run-support board with the Sunday clock locked before outcomes.

Run snaps are regular-season coverage-position snaps with no pass result.
Locked outcomes are tackle rate and assist rate. Do not recut after seeing
these rates.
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
    cov = reg[reg.lined_up_position.astype(str).isin(CB_POS) & reg.pass_result.isna()].copy()
    cov["tackle"] = as_bool(cov.tackle).astype(float)
    cov["assist"] = as_bool(cov.assist).astype(float)
    keys = cov[["game_id", "play_id", "nfl_id", "tackle", "assist"]].drop_duplicates()
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        tackle_rate=("tackle", "mean"),
        assist_rate=("assist", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    cb = left.merge(board, on="nfl_id")
    cb40 = cb[(cb.nfl_position.eq("CB")) & (cb.run_snaps >= 40)].copy()
    report = {
        "run_rows": int(len(merged)),
        "cb40_n": int(len(cb40)),
        "disp_median": float(cb40.sunday_disp.median()) if len(cb40) else None,
        "sunday_tackle": pair(cb40, "sunday_disp", "tackle_rate"),
        "sunday_assist": pair(cb40, "sunday_disp", "assist_rate"),
        "forty_tackle": pair(cb40, "forty", "tackle_rate"),
        "years_tackle": {str(int(y)): pair(g, "sunday_disp", "tackle_rate", min_n=6) for y, g in cb40.groupby("draft_year")},
        "years_assist": {str(int(y)): pair(g, "sunday_disp", "assist_rate", min_n=6) for y, g in cb40.groupby("draft_year")},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
