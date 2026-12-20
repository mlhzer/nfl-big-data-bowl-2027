"""Extract event-level and player-level Combine tracking features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

from bdb2027.kinematics import summarize_trace
from bdb2027.positions import group_combine_position

PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

COD_DRILLS = {
    "SHORT_SHUTTLE",
    "THREE_CONE_DRILL",
    "SKILL_DRILLS_WR",
    "SKILL_DRILLS_DB",
    "SKILL_DRILLS_TE",
    "SKILL_DRILLS_DL",
    "SKILL_DRILLS_OL",
    "SKILL_DRILLS_LB",
}


def signed_accel(s: np.ndarray) -> np.ndarray:
    sm = pd.Series(s, dtype=float).rolling(3, center=True, min_periods=1).mean().to_numpy()
    return np.gradient(sm, 0.1)


def break_features(tr: pd.DataFrame) -> dict:
    """COD / brake / burst features for drills with redirection."""
    d = tr.sort_values("time")
    s = d["s"].to_numpy(dtype=float)
    direc = d["dir"].to_numpy(dtype=float)
    if len(s) < 8:
        return {
            "brake_peak": np.nan,
            "reaccel_peak": np.nan,
            "min_speed_cod": np.nan,
            "speed_drop_cod": np.nan,
            "cod_frame": np.nan,
            "burst_after_cod": np.nan,
        }
    a = signed_accel(s)
    # Heading change with speed floor.
    delta = np.zeros(len(s))
    raw = np.diff(direc)
    raw = (raw + 180.0) % 360.0 - 180.0
    delta[1:] = np.abs(raw)
    fast = s >= 1.5
    score = np.where(fast, delta, 0.0)
    # Prefer a late-middle plant, not the start burst.
    lo, hi = max(3, int(0.2 * len(s))), min(len(s) - 3, int(0.85 * len(s)))
    window = score[lo:hi]
    if window.size == 0 or np.nanmax(window) < 12:
        cod = int(np.nanargmin(s[lo:hi]) + lo) if hi > lo else int(np.nanargmin(s))
    else:
        cod = int(np.nanargmax(window) + lo)

    pre = slice(max(0, cod - 8), cod + 1)
    post = slice(cod, min(len(s), cod + 12))
    brake_peak = float(np.nanmin(a[pre])) if cod > 0 else np.nan
    reaccel_peak = float(np.nanmax(a[post])) if cod < len(s) - 1 else np.nan
    min_speed = float(np.nanmin(s[pre]))
    peak_before = float(np.nanmax(s[: cod + 1]))
    burst_after = float(np.nanmax(s[post]) - s[cod]) if post.stop - post.start > 1 else np.nan
    return {
        "brake_peak": brake_peak,
        "reaccel_peak": reaccel_peak,
        "min_speed_cod": min_speed,
        "speed_drop_cod": peak_before - min_speed,
        "cod_frame": float(cod),
        "burst_after_cod": burst_after,
    }


def forty_features(tr: pd.DataFrame) -> dict:
    d = tr.sort_values("time")
    s = d["s"].to_numpy(dtype=float)
    x = d["x"].to_numpy(dtype=float)
    y = d["y"].to_numpy(dtype=float)
    step = np.clip(np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])), 0, 2)
    step[0] = 0.0
    dist = np.cumsum(step)
    t = np.arange(len(d)) * 0.1
    def t_at(yd):
        if dist[-1] < yd:
            return np.nan
        return float(np.interp(yd, dist, t))
    peak_i = int(np.nanargmax(s))
    return {
        "forty_time_to_10yd": t_at(10.0),
        "forty_time_to_20yd": t_at(20.0),
        "forty_time_to_40yd": t_at(40.0),
        "forty_peak_speed": float(np.nanmax(s)),
        "forty_speed_at_10yd": float(np.interp(10.0, dist, s)) if dist[-1] >= 10 else np.nan,
        "forty_accel_peak": float(np.nanmax(signed_accel(s))),
        "forty_time_to_peak_speed": float(t[peak_i]),
        "forty_speed_hold": float(np.nanmean(s[-8:])) if len(s) >= 8 else float(np.nanmean(s)),
    }


def main() -> None:
    tracking = pd.read_parquet(PROCESSED / "combine_tracking.parquet")
    tracking = tracking[tracking["entity_type"] == "PLAYER"].copy()
    results = pd.read_parquet(PROCESSED / "combine_results.parquet")
    players = pd.read_parquet(PROCESSED / "players.parquet")

    rows = []
    grouped = tracking.groupby("event_id", sort=False)
    for event_id, tr in tqdm(grouped, total=tracking["event_id"].nunique(), desc="combine events"):
        meta = tr.iloc[0]
        feat = summarize_trace(tr)
        feat.update(
            {
                "event_id": event_id,
                "nfl_id": int(meta["nfl_id"]),
                "draft_year": int(meta["draft_year"]),
                "drill_type": meta["drill_type"],
                "drill_name": meta["drill_name"],
                "attempt": int(meta["attempt"]),
            }
        )
        if meta["drill_type"] == "FORTY_YARD_DASH":
            feat.update(forty_features(tr))
        if meta["drill_type"] in COD_DRILLS:
            feat.update(break_features(tr))
        rows.append(feat)

    events = pd.DataFrame(rows)
    events.to_parquet(OUT / "combine_event_features.parquet", index=False)

    # Player-level: best (max) athletic feats, min times.
    max_cols = [
        "peak_speed",
        "peak_accel",
        "burst_1s",
        "speed_p90",
        "reaccel_peak",
        "burst_after_cod",
        "forty_peak_speed",
        "forty_speed_at_10yd",
        "forty_accel_peak",
        "forty_speed_hold",
    ]
    min_cols = [
        "peak_brake",
        "brake_peak",
        "forty_time_to_10yd",
        "forty_time_to_20yd",
        "forty_time_to_40yd",
        "time_to_5yds",
        "time_to_8yds",
        "min_speed_cod",
    ]

    pieces = []
    for drill, g in events.groupby("drill_type"):
        agg = {"nfl_id": g.groupby("nfl_id").size().rename("n_events")}
        player = pd.DataFrame({"nfl_id": g["nfl_id"].unique()})
        gb = g.groupby("nfl_id")
        for c in max_cols:
            if c in g.columns:
                player[f"{drill}__{c}__best"] = player["nfl_id"].map(gb[c].max())
        for c in min_cols:
            if c in g.columns:
                player[f"{drill}__{c}__best"] = player["nfl_id"].map(gb[c].min())
        for c in ["path_efficiency", "mean_heading_change", "cod_events", "speed_drop_cod"]:
            if c in g.columns:
                player[f"{drill}__{c}__mean"] = player["nfl_id"].map(gb[c].mean())
        player[f"{drill}__n_events"] = player["nfl_id"].map(gb.size())
        pieces.append(player.set_index("nfl_id"))

    player_feat = pd.concat(pieces, axis=1).reset_index()
    base = players.merge(results, on=["nfl_id", "draft_year"], how="left")
    base["pos_group"] = base["combine_position"].map(group_combine_position)
    out = base.merge(player_feat, on="nfl_id", how="left")
    out.to_parquet(OUT / "combine_player_features.parquet", index=False)
    print(f"events {len(events)} players {len(out)} cols {out.shape[1]}")
    print(f"wrote {OUT / 'combine_event_features.parquet'}")
    print(f"wrote {OUT / 'combine_player_features.parquet'}")


if __name__ == "__main__":
    main()
