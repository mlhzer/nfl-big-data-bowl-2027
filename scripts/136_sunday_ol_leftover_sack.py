"""Sunday OL leftover sack after the official forty.

Locked board is Combine OL with at least 40 pass-block snaps. Sunday
first-second displacement stays the movement clock. More movement currently
tracks distress. Do not freeze if year or position leftovers fail.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
OL_POS = {"T", "G", "C"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def residual_pair(df, feat, y, controls, min_n=15):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < min_n:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    ol = plays[
        plays.season_type.eq("REG")
        & plays.pressure_allowed.notna()
        & plays.lined_up_position.astype(str).isin(OL_POS)
    ].copy()
    ol["sack_allowed"] = num(ol.sack_allowed)
    merged = ol.merge(kin[["game_id", "play_id", "nfl_id", "disp_1s"]], on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id").agg(
        pass_block_snaps=("play_id", "size"),
        sunday_disp=("disp_1s", "mean"),
        sack_rate=("sack_allowed", "mean"),
    )
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    ol40 = left.merge(board, on="nfl_id")
    ol40 = ol40[(ol40.combine_position == "OL") & (ol40.pass_block_snaps >= 40)].copy()
    ol40["tackle"] = ol40.nfl_position.eq("T").astype(int)
    ol40["guard"] = ol40.nfl_position.eq("G").astype(int)
    complete = ol40.dropna(subset=["sunday_disp", "sack_rate", "forty"]).copy()
    wave = pd.read_csv(OUT / "ol_wave_players.csv")[["nfl_id", "burst_1s"]]
    complete = complete.merge(wave, on="nfl_id", how="left")
    report = {
        "n": int(len(ol40)),
        "n_complete": int(len(complete)),
        "sack_after_forty": residual_pair(complete, "sunday_disp", "sack_rate", ["forty"]),
        "sack_after_forty_pos": residual_pair(
            complete, "sunday_disp", "sack_rate", ["forty", "tackle", "guard"]
        ),
        "years": {
            str(int(y)): residual_pair(g, "sunday_disp", "sack_rate", ["forty"], min_n=10)
            for y, g in complete.groupby("draft_year")
        },
        "tackles": residual_pair(
            complete[complete.nfl_position.eq("T")], "sunday_disp", "sack_rate", ["forty"], min_n=10
        ),
        "guards": residual_pair(
            complete[complete.nfl_position.eq("G")], "sunday_disp", "sack_rate", ["forty"], min_n=10
        ),
        "wave_after_forty": residual_pair(complete, "burst_1s", "sack_rate", ["forty"]),
        "wave_vs_sunday_leftover": residual_pair(
            complete.dropna(subset=["burst_1s"]), "burst_1s", "sunday_disp", ["forty"]
        ),
    }
    (OUT / "sunday_ol_leftover_sack_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
