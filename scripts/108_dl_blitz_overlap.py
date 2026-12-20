"""Census of DL blitz snaps versus the locked rush board.

Checks whether the blitz board is a distinct snap set or the same get-off
sample under another flag. No outcome recut is made from this census.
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
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"])


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    dl = reg[reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    dl["blitz"] = as_bool(dl.blitzing)
    rush = dl[dl.player_get_off.notna()]
    report = {
        "dl_rows": int(len(dl)),
        "blitz_share_dl": float(dl.blitz.mean()),
        "get_off_rows": int(len(rush)),
        "blitz_share_among_get_off": float(rush.blitz.mean()) if len(rush) else None,
        "get_off_share_among_blitz": float(dl.loc[dl.blitz, "player_get_off"].notna().mean()) if dl.blitz.any() else None,
        "pass_result_share_among_blitz": float(dl.loc[dl.blitz, "pass_result"].notna().mean()) if dl.blitz.any() else None,
    }
    left = players.merge(combine[["nfl_id", "combine_position"]], on="nfl_id", how="left")
    counts = dl.groupby("nfl_id").agg(dl_snaps=("play_id", "size"), blitz_snaps=("blitz", "sum")).reset_index()
    rush_counts = rush.groupby("nfl_id").size().rename("rush_snaps").reset_index()
    board = left.merge(counts, on="nfl_id").merge(rush_counts, on="nfl_id", how="left").merge(
        outcomes[["nfl_id", "pressure_rate_def"]], on="nfl_id", how="left"
    )
    board = board[(board.combine_position == "DL") & (board.blitz_snaps >= 40)].copy()
    both = board[["blitz_snaps", "rush_snaps"]].dropna()
    rho = None
    if len(both) >= 8:
        rho = float(spearmanr(both.blitz_snaps, both.rush_snaps)[0])
    report.update(
        {
            "dl40_n": int(len(board)),
            "median_blitz_snaps": float(board.blitz_snaps.median()),
            "median_rush_snaps": float(board.rush_snaps.median()),
            "blitz_vs_rush_snaps": {"n": int(len(both)), "rho": rho},
            "share_blitz_ge_rush": float((board.blitz_snaps >= board.rush_snaps.fillna(0)).mean()),
        }
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
