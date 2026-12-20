"""DL blitz board with Sunday get-off clocks locked before outcomes.

Blitz snaps are regular-season DL snaps with blitzing true. Get-off stays
the primary Sunday DL board. Do not recut after seeing these rates.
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


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    print("blitzing_share", float(as_bool(reg.blitzing).mean()) if "blitzing" in reg.columns else None)
    dl = reg[reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    blitz = dl[as_bool(dl.blitzing)].copy()
    blitz["player_get_off"] = num(blitz.player_get_off)
    blitz["got_pressure"] = blitz.time_to_pressure.notna() | num(blitz.sack).fillna(0).gt(0)
    keys = blitz[["game_id", "play_id", "nfl_id", "player_get_off", "got_pressure"]].drop_duplicates()
    merged = keys.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"], how="left")
    board = merged.groupby("nfl_id").agg(
        blitz_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        mean_get_off=("player_get_off", "mean"),
        pressure_rate=("got_pressure", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    use = left.merge(board, on="nfl_id")
    # Locked snap floor stays 40 when available; report thinner boards separately.
    dl40 = use[(use.combine_position == "DL") & (use.blitz_snaps >= 40)].copy()
    dl20 = use[(use.combine_position == "DL") & (use.blitz_snaps >= 20)].copy()
    report = {
        "blitz_rows": int(len(merged)),
        "blitz_players": int(merged.nfl_id.nunique()),
        "dl40_n": int(len(dl40)),
        "dl20_n": int(len(dl20)),
        "dl20_disp_get_off": pair(dl20, "sunday_disp", "mean_get_off"),
        "dl20_disp_pressure": pair(dl20, "sunday_disp", "pressure_rate"),
        "dl20_years_get_off": {str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in dl20.groupby("draft_year")},
        "dl20_edge_get_off": pair(dl20[dl20.nfl_position.isin(EDGE)], "sunday_disp", "mean_get_off"),
        "forty_get_off": pair(dl20, "forty", "mean_get_off"),
        "note": "40-snap blitz board is reported first. The 20-snap board is a thin companion, not a recut primary.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
