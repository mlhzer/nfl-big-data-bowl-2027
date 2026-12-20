"""BODY_CONTROL season/Sunday checks and long-pull pressure holdouts."""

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
RUSH_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def onset_clocks(tracking, drill):
    recs = []
    for _, g in tracking[tracking.drill_name == drill].groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        x = d.x.to_numpy(float)
        y = d.y.to_numpy(float)
        onset = 0
        hit = np.where(s >= 1.0)[0]
        if hit.size:
            onset = int(hit[0])
        end = min(onset + 10, len(s) - 1)
        t5 = np.where(s[onset:] >= 5.0)[0]
        recs.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan,
                "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
                "peak": float(np.nanmax(s)),
            }
        )
    return pd.DataFrame(recs).groupby("nfl_id")[["disp_1s", "time_to_5", "peak"]].mean().reset_index()


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"]
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[
        (plays.season_type == "REG")
        & plays.player_get_off.notna()
        & plays.lined_up_position.astype(str).isin(RUSH_POS)
    ].copy()
    reg["got_pressure"] = reg.time_to_pressure.notna() | num(reg.sack).fillna(0).gt(0)
    season = reg.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"), get_off=("player_get_off", "mean"), pressure=("got_pressure", "mean")
    ).reset_index()

    body = onset_clocks(tracking, "BODY_CONTROL_DRILL")
    dl = outcomes.merge(body, on="nfl_id")
    dl = dl[(dl.combine_position == "DL") & (dl.rush_snaps.fillna(0) >= 40)]
    merged = season.merge(dl[["nfl_id", "draft_year", "nfl_position", "disp_1s"]], on="nfl_id")
    merged = merged[merged.snaps >= 40]

    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    sunday = (
        kin.merge(reg[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
        .groupby("nfl_id")
        .disp_1s.mean()
        .rename("sunday_disp")
        .reset_index()
    )
    sunday_board = dl.merge(sunday, on="nfl_id")

    report = {
        "body_control": {
            "n": int(len(dl)),
            "season_pressure": {},
            "interior_season_pressure": {},
            "sunday": {
                "disp_sunday": pair(sunday_board, "disp_1s", "sunday_disp"),
                "sunday_pressure": pair(sunday_board, "sunday_disp", "pressure_rate_def"),
                "sunday_get_off": pair(sunday_board, "sunday_disp", "mean_get_off"),
                "years_disp_sunday": {
                    str(int(y)): pair(g, "disp_1s", "sunday_disp", min_n=6) for y, g in sunday_board.groupby("draft_year")
                },
                "edge_disp_sunday": pair(sunday_board[sunday_board.nfl_position.isin(["DE", "OLB"])], "disp_1s", "sunday_disp"),
                "interior_disp_sunday": pair(sunday_board[sunday_board.nfl_position.isin(["DT", "NT"])], "disp_1s", "sunday_disp"),
            },
        }
    }
    for (draft, seas), g in merged.groupby(["draft_year", "season"]):
        report["body_control"]["season_pressure"][f"{int(draft)}_{int(seas)}"] = pair(g, "disp_1s", "pressure", min_n=6)
    interior = merged[merged.nfl_position.isin(["DT", "NT"])]
    for (draft, seas), g in interior.groupby(["draft_year", "season"]):
        report["body_control"]["interior_season_pressure"][f"{int(draft)}_{int(seas)}"] = pair(g, "disp_1s", "pressure", min_n=6)

    pull = onset_clocks(tracking, "OL_PULL_DRILL_LONG_PULL_RIGHT")
    ol = pd.read_csv(OUT / "ol_wave_players.csv").merge(pull, on="nfl_id")
    ol40 = ol[ol.pass_block_snaps.fillna(0) >= 40]
    report["long_pull"] = {
        "n": int(len(ol40)),
        "t5_pressure": pair(ol40, "time_to_5", "pressure_rate"),
        "t5_sack": pair(ol40, "time_to_5", "sack_rate"),
        "t5_forty": pair(ol40, "time_to_5", "forty"),
        "peak_forty": pair(ol40, "peak", "forty"),
        "years_pressure": {str(int(y)): pair(g, "time_to_5", "pressure_rate", min_n=6) for y, g in ol40.groupby("draft_year")},
        "years_sack": {str(int(y)): pair(g, "time_to_5", "sack_rate", min_n=6) for y, g in ol40.groupby("draft_year")},
        "positions_pressure": {
            str(pos): pair(g, "time_to_5", "pressure_rate", min_n=6) for pos, g in ol40.groupby("nfl_position")
        },
    }

    with open(OUT / "body_control_long_pull_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
