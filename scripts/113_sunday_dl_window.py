"""Window detector for Sunday DL first-second displacement.

Locked primary stays displacement 1.0 s after ball snap. Companion windows
are 0.8 s and 1.2 s. Do not switch the locked window after seeing outcomes.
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
WINDOWS = {"0.8s": 8, "1.0s": 10, "1.2s": 12}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def window_disp(tr: pd.DataFrame) -> dict:
    d = tr.sort_values("time")
    x = d["x"].to_numpy(dtype=float)
    y = d["y"].to_numpy(dtype=float)
    events = d["event"].astype(str).to_numpy()
    if len(d) < 9:
        return {}
    snap_idx = np.where(events == "ball_snap")[0]
    snap = int(snap_idx[0]) if snap_idx.size else 0
    step = np.clip(np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])), 0, 2.5)
    step[0] = 0
    dist = np.cumsum(step)
    dist_post = dist[snap:] - dist[snap]
    out = {}
    for name, idx in WINDOWS.items():
        out[name] = float(dist_post[min(idx, len(dist_post) - 1)]) if len(dist_post) else np.nan
    return out


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    rush = reg[reg.player_get_off.notna() & reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    rush["player_get_off"] = num(rush.player_get_off)
    rush["got_pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    keys = rush[["game_id", "play_id", "nfl_id", "season", "player_get_off", "got_pressure"]].drop_duplicates()
    parts = []
    for season in (2023, 2024, 2025):
        season_keys = keys[keys.season == season][["game_id", "play_id", "nfl_id"]].drop_duplicates()
        path = PROC / f"game_tracking_{season}.parquet"
        print("load", path, flush=True)
        gt = pd.read_parquet(path, columns=["game_id", "play_id", "nfl_id", "time", "x", "y", "event"])
        gt = gt.merge(season_keys, on=["game_id", "play_id", "nfl_id"])
        print(season, "frames", len(gt), "groups", gt.groupby(["game_id", "play_id", "nfl_id"]).ngroups, flush=True)
        rows = []
        for (game_id, play_id, nfl_id), tr in gt.groupby(["game_id", "play_id", "nfl_id"], sort=False):
            feat = window_disp(tr)
            if not feat:
                continue
            feat.update({"game_id": game_id, "play_id": play_id, "nfl_id": nfl_id})
            rows.append(feat)
        parts.append(pd.DataFrame(rows))
    windows = pd.concat(parts, ignore_index=True)
    merged = keys.merge(windows, on=["game_id", "play_id", "nfl_id"])
    board = merged.groupby("nfl_id")[list(WINDOWS) + ["player_get_off", "got_pressure"]].mean().reset_index()
    board = board.rename(columns={"player_get_off": "mean_get_off", "got_pressure": "pressure_rate"})
    snaps = merged.groupby("nfl_id").size().rename("rush_snaps").reset_index()
    left = players.merge(combine[["nfl_id", "combine_position"]], on="nfl_id", how="left")
    dl40 = left.merge(snaps, on="nfl_id").merge(board, on="nfl_id")
    dl40 = dl40[(dl40.combine_position == "DL") & (dl40.rush_snaps >= 40)].copy()
    report = {"n": int(len(dl40)), "primary": "1.0s"}
    for feat in WINDOWS:
        report[feat] = {
            "get_off": pair(dl40, feat, "mean_get_off"),
            "pressure": pair(dl40, feat, "pressure_rate"),
            "years_get_off": {str(int(y)): pair(g, feat, "mean_get_off", min_n=6) for y, g in dl40.groupby("draft_year")},
            "vs_primary": pair(dl40, feat, "1.0s") if feat != "1.0s" else {"n": int(len(dl40)), "rho": 1.0, "p": 0.0},
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
