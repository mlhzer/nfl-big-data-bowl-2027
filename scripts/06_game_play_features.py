"""Extract Sunday play-level kinematics for the rookie cohort (REG only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def play_features(tr: pd.DataFrame) -> dict:
    d = tr.sort_values("time")
    s = d["s"].to_numpy(dtype=float)
    a = d["a"].to_numpy(dtype=float)
    x = d["x"].to_numpy(dtype=float)
    y = d["y"].to_numpy(dtype=float)
    events = d["event"].astype(str).to_numpy()
    n = len(d)
    if n < 5:
        return {}

    snap_idx = np.where(events == "ball_snap")[0]
    snap = int(snap_idx[0]) if snap_idx.size else 0
    post = slice(snap, n)
    s_post = s[post]
    # First second and first 1.5s after snap.
    n1 = min(len(s_post), 11)
    n15 = min(len(s_post), 16)
    step = np.clip(np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])), 0, 2.5)
    step[0] = 0
    dist = np.cumsum(step)
    dist_post = dist[post] - dist[snap]

    def first_time_speed(th):
        hit = np.where(s_post >= th)[0]
        return float(hit[0] * 0.1) if hit.size else np.nan

    pass_idx = np.where(events == "pass_forward")[0]
    sep_speed = float(s[pass_idx[0]]) if pass_idx.size else np.nan

    # Signed accel from speed.
    sm = pd.Series(s, dtype=float).rolling(3, center=True, min_periods=1).mean().to_numpy()
    signed = np.gradient(sm, 0.1)

    return {
        "n_frames": n,
        "speed_at_snap": float(s[snap]),
        "peak_speed": float(np.nanmax(s_post)),
        "burst_1s": float(np.nanmax(s_post[:n1]) - s_post[0]) if n1 else np.nan,
        "peak_speed_1s": float(np.nanmax(s_post[:n1])) if n1 else np.nan,
        "peak_speed_15": float(np.nanmax(s_post[:n15])) if n15 else np.nan,
        "disp_1s": float(dist_post[min(10, len(dist_post) - 1)]) if len(dist_post) else np.nan,
        "time_to_2yds": first_time_speed(2.0),
        "time_to_4yds": first_time_speed(4.0),
        "time_to_6yds": first_time_speed(6.0),
        "peak_accel_mag": float(np.nanmax(a[post])),
        "peak_signed_accel": float(np.nanmax(signed[post])),
        "peak_brake": float(np.nanmin(signed[post])),
        "speed_at_pass": sep_speed,
        "path_yd": float(dist_post[-1]) if len(dist_post) else np.nan,
    }


def process_season(season: int, reg_keys: pd.DataFrame) -> pd.DataFrame:
    path = PROCESSED / f"game_tracking_{season}.parquet"
    print("load", path)
    gt = pd.read_parquet(path)
    gt = gt.merge(reg_keys, on="game_id", how="inner")
    print(season, "REG frames", len(gt), "plays", gt.groupby(["game_id", "play_id", "nfl_id"]).ngroups)
    rows = []
    grouped = gt.groupby(["game_id", "play_id", "nfl_id"], sort=False)
    for (game_id, play_id, nfl_id), tr in tqdm(grouped, total=grouped.ngroups, desc=f"season {season}"):
        feat = play_features(tr)
        if not feat:
            continue
        feat.update({"game_id": game_id, "play_id": play_id, "nfl_id": nfl_id, "season": season})
        rows.append(feat)
    return pd.DataFrame(rows)


def main() -> None:
    games = pd.read_parquet(PROCESSED / "games.parquet")
    reg_keys = games.loc[games["season_type"] == "REG", ["game_id", "season"]].drop_duplicates()
    parts = []
    for season in (2023, 2024, 2025):
        keys = reg_keys[reg_keys["season"] == season][["game_id"]]
        parts.append(process_season(season, keys))
    plays = pd.concat(parts, ignore_index=True)
    plays.to_parquet(OUT / "game_play_kinematics.parquet", index=False)

    player = plays.groupby("nfl_id").agg(
        game_plays=("play_id", "size"),
        game_peak_speed=("peak_speed", "mean"),
        game_peak_speed_p90=("peak_speed", lambda s: float(np.nanpercentile(s, 90))),
        game_burst_1s=("burst_1s", "mean"),
        game_disp_1s=("disp_1s", "mean"),
        game_time_to_2yds=("time_to_2yds", "median"),
        game_time_to_4yds=("time_to_4yds", "median"),
        game_time_to_6yds=("time_to_6yds", "median"),
        game_peak_accel=("peak_signed_accel", "mean"),
        game_peak_brake=("peak_brake", "mean"),
        game_speed_at_pass=("speed_at_pass", "mean"),
    ).reset_index()
    player.to_parquet(OUT / "game_player_kinematics.parquet", index=False)
    print("play rows", len(plays), "players", player.nfl_id.nunique())


if __name__ == "__main__":
    main()
