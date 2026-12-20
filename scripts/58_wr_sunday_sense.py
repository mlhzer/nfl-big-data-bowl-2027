"""Football-sense checks for Sunday WR first-second displacement."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
WR_POS = {"WR", "SLOT_WR"}
DEEP = {"GO", "POST", "CORNER", "FADE", "SEAM"}
SHORT = {"SLANT", "HITCH", "OUT", "IN", "FLAT", "SCREEN", "QUICK"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    rec = reg[
        reg.lined_up_position.astype(str).isin(WR_POS) & reg.separation_at_pass_forward.notna()
    ].copy()
    rec["sep"] = num(rec.separation_at_pass_forward)
    rec["cushion"] = num(rec.cushion)
    rec["air"] = num(rec.pass_length) if "pass_length" in rec.columns else np.nan
    merged = kin.merge(rec[["game_id", "play_id", "nfl_id", "sep", "cushion", "route_ran", "pass_length"]], on=["game_id", "play_id", "nfl_id"])
    merged["pass_length"] = num(merged.pass_length)
    player = merged.groupby("nfl_id").agg(
        sunday_disp=("disp_1s", "mean"),
        target_cushion=("cushion", "mean"),
        target_air=("pass_length", "mean"),
        target_sep=("sep", "mean"),
        deep_rate=("route_ran", lambda s: s.astype(str).isin(DEEP).mean()),
        short_rate=("route_ran", lambda s: s.astype(str).isin(SHORT).mean()),
    ).reset_index()
    wr = outcomes[(outcomes.combine_position == "WR") & (outcomes.targets.fillna(0) >= 20)].merge(player, on="nfl_id")
    report = {
        "n": int(len(wr)),
        "disp_sep": pair(wr, "sunday_disp", "mean_sep"),
        "disp_target_sep": pair(wr, "sunday_disp", "target_sep"),
        "disp_cushion": pair(wr, "sunday_disp", "target_cushion"),
        "disp_air": pair(wr, "sunday_disp", "target_air"),
        "disp_deep_rate": pair(wr, "sunday_disp", "deep_rate"),
        "disp_short_rate": pair(wr, "sunday_disp", "short_rate"),
        "cushion_sep": pair(wr, "target_cushion", "mean_sep"),
        "air_sep": pair(wr, "target_air", "mean_sep"),
        "play_level_disp_sep": pair(merged, "disp_1s", "sep", min_n=20),
        "play_level_n": int(len(merged)),
        "disp_sep_after_cushion": None,
    }
    use = wr[["sunday_disp", "mean_sep", "target_cushion"]].apply(num).dropna()
    if len(use) >= 15:
        rx = sm.OLS(use.sunday_disp, sm.add_constant(use[["target_cushion"]])).fit().resid
        ry = sm.OLS(use.mean_sep, sm.add_constant(use[["target_cushion"]])).fit().resid
        rho, p = spearmanr(rx, ry)
        report["disp_sep_after_cushion"] = {"n": int(len(use)), "rho": float(rho), "p": float(p)}
    with open(OUT / "wr_sunday_sense_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
