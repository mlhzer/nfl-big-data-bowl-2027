"""Official stopwatch baselines on the locked OL, DL, and CB boards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "outputs"
PROC = ROOT / "data" / "processed"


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


def block(board, outcome):
    return {
        "forty": pair(board, "forty", outcome),
        "short_shuttle": pair(board, "short_shuttle", outcome),
        "three_cone": pair(board, "three_cone", outcome),
        "ten_yd_split": pair(board, "ten_yd_split", outcome),
        "years_forty": year_links(board, "forty", outcome),
    }


def main() -> None:
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    extra = [c for c in ["short_shuttle", "three_cone", "ten_yd_split"] if c not in outcomes.columns]
    board = outcomes.merge(combine[["nfl_id"] + extra], on="nfl_id", how="left") if extra else outcomes.copy()

    ol40 = board[(board.combine_position == "OL") & (board.pass_block_snaps.fillna(0) >= 40)].copy()
    dl40 = board[(board.combine_position == "DL") & (board.rush_snaps.fillna(0) >= 40)].copy()
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    keep = [c for c in ["nfl_id", "short_shuttle", "three_cone", "ten_yd_split"] if c in board.columns]
    cb_board = cb.merge(board[keep], on="nfl_id", how="left")

    report = {
        "ol40_n": int(len(ol40)),
        "ol40_sack": block(ol40, "sack_rate"),
        "ol40_pressure": block(ol40, "pressure_rate"),
        "dl40_n": int(len(dl40)),
        "dl40_get_off": block(dl40, "mean_get_off"),
        "dl40_pressure": block(dl40, "pressure_rate_def"),
        "cb_n": int(len(cb_board)),
        "cb_epa": block(cb_board, "coverage_epa"),
        "missing": {
            "ol40_forty": int(ol40.forty.isna().sum()),
            "dl40_forty": int(dl40.forty.isna().sum()),
            "cb_forty": int(cb_board.forty.isna().sum()) if "forty" in cb_board.columns else None,
        },
    }
    with open(OUT / "stopwatch_baseline_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
