"""DL run-snap board with clocks locked before outcome links.

Run snaps are regular-season DL snaps with no pass result. Locked outcomes
are tackle rate and tackle-for-loss rate. Sunday first-second displacement
is the locked movement clock. Combine clocks stay the already audited ones.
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
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
EDGE = {"DE", "OLB"}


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


def year_links(df, feat, y) -> dict:
    return {str(int(year)): pair(g, feat, y, min_n=6) for year, g in df.groupby("draft_year")}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    dl = reg[reg.lined_up_position.astype(str).isin(DL_POS) & reg.pass_result.isna()].copy()
    dl["tackle"] = as_bool(dl.tackle).astype(float) if "tackle" in dl.columns else num(dl.tackle)
    dl["tackle_for_loss"] = as_bool(dl.tackle_for_loss).astype(float)
    keys = dl[["game_id", "play_id", "nfl_id", "tackle", "tackle_for_loss"]].drop_duplicates()
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        tackle_rate=("tackle", "mean"),
        tfl_rate=("tackle_for_loss", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    dl40 = left.merge(board, on="nfl_id")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.run_snaps >= 40)].copy()
    edge = dl40[dl40.nfl_position.isin(EDGE)]
    interior = dl40[~dl40.nfl_position.isin(EDGE)]
    report = {
        "run_rows": int(len(merged)),
        "dl40_n": int(len(dl40)),
        "edge_n": int(len(edge)),
        "interior_n": int(len(interior)),
        "sunday_tackle": pair(dl40, "sunday_disp", "tackle_rate"),
        "sunday_tfl": pair(dl40, "sunday_disp", "tfl_rate"),
        "forty_tackle": pair(dl40, "forty", "tackle_rate"),
        "forty_tfl": pair(dl40, "forty", "tfl_rate"),
        "years_tackle": year_links(dl40, "sunday_disp", "tackle_rate"),
        "years_tfl": year_links(dl40, "sunday_disp", "tfl_rate"),
        "edge_tackle": pair(edge, "sunday_disp", "tackle_rate"),
        "interior_tackle": pair(interior, "sunday_disp", "tackle_rate"),
        "edge_tfl": pair(edge, "sunday_disp", "tfl_rate"),
        "interior_tfl": pair(interior, "sunday_disp", "tfl_rate"),
        "play_disp_tackle": pair(merged, "disp_1s", "tackle", min_n=20),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
