"""Pre-specified pass-pro mirror clocks vs OL sack and pressure."""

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
MIRROR = {"PASS_PRO_MIRROR_DRILL", "PASS_PRO-MIRROR_DRILL"}
OL_POS = {"T", "G", "C"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def event_clocks(g: pd.DataFrame) -> dict:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    n = len(s)
    # Onset: first frame at or above 1.0 yd/s. 2025 clips can start already moving.
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t = np.arange(n) * 0.1
    # First-second path from onset, yards from x/y.
    end = min(onset + 10, n - 1)
    path = float(np.hypot(np.diff(x[onset : end + 1]), np.diff(y[onset : end + 1])).sum()) if end > onset else np.nan
    disp = float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan
    burst = float(s[end] - s[onset]) if end > onset else np.nan
    # Time from onset to 2 yd/s.
    after = np.where(s[onset:] >= 2.0)[0]
    t2 = float(after[0] * 0.1) if after.size else np.nan
    # First speed peak in the first 3 s after onset, then brake over the next 1.5 s.
    win = s[onset : min(onset + 31, n)]
    if len(win) >= 5:
        peak_i = int(np.nanargmax(win))
        peak = float(win[peak_i])
        brake_end = min(peak_i + 15, len(win) - 1)
        post = win[peak_i : brake_end + 1]
        min_after = float(np.nanmin(post)) if len(post) else np.nan
        drop = float(peak - min_after) if np.isfinite(min_after) else np.nan
    else:
        peak, min_after, drop = np.nan, np.nan, np.nan
    return {
        "onset_s": onset * 0.1,
        "start_speed": float(s[0]),
        "path_1s": path,
        "disp_1s": disp,
        "burst_1s": burst,
        "time_to_2": t2,
        "first_peak": peak,
        "post_peak_min": min_after,
        "brake_drop": drop,
        "duration_s": float(t[-1]) if n else np.nan,
        "peak_speed": float(np.nanmax(s)),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name.isin(MIRROR))]
    rows = []
    for event_id, g in tracking.groupby("event_id"):
        rec = event_clocks(g)
        rec["event_id"] = event_id
        rec["nfl_id"] = int(g.nfl_id.iloc[0])
        rec["draft_year"] = int(g.draft_year.iloc[0])
        rec["attempt"] = int(pd.to_numeric(g.attempt.iloc[0], errors="coerce") or 1)
        rows.append(rec)
    events = pd.DataFrame(rows)
    player = events.groupby("nfl_id").mean(numeric_only=True).reset_index()

    players = pd.read_parquet(PROC / "players.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    base = player.merge(players[["nfl_id", "display_name", "nfl_position"]], on="nfl_id")
    base = base.merge(outcomes[["nfl_id", "pass_block_snaps", "sack_rate", "pressure_rate"]], on="nfl_id", how="left")
    base = base.merge(combine[["nfl_id", "forty"]], on="nfl_id", how="left")
    ol = base[base.nfl_position.isin(OL_POS) & (base.pass_block_snaps.fillna(0) >= 40)].copy()

    clocks = ["disp_1s", "path_1s", "burst_1s", "time_to_2", "brake_drop", "first_peak"]
    report = {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "attempts_per_player": {str(int(k)): int(v) for k, v in events.groupby("nfl_id").size().value_counts().to_dict().items()},
        "clip": {
            str(int(y)): {
                "n_events": int((events.draft_year == y).sum()),
                "median_duration": float(events.loc[events.draft_year == y, "duration_s"].median()),
                "median_start_speed": float(events.loc[events.draft_year == y, "start_speed"].median()),
                "median_disp_1s": float(events.loc[events.draft_year == y, "disp_1s"].median()),
                "median_time_to_2": float(events.loc[events.draft_year == y, "time_to_2"].median()),
                "median_brake_drop": float(events.loc[events.draft_year == y, "brake_drop"].median()),
            }
            for y in sorted(events.draft_year.unique())
        },
        "n_ol40": int(len(ol)),
        "links": {},
        "years": {},
        "positions": {},
        "holdout_2025": {},
    }
    for feat in clocks:
        report["links"][feat] = {
            "sack": pair(ol, feat, "sack_rate"),
            "pressure": pair(ol, feat, "pressure_rate"),
            "forty": pair(ol, feat, "forty"),
        }
        report["years"][feat] = {
            str(int(y)): {
                "sack": pair(g, feat, "sack_rate", min_n=6),
                "pressure": pair(g, feat, "pressure_rate", min_n=6),
            }
            for y, g in ol.groupby("draft_year")
        }
        report["positions"][feat] = {
            str(pos): {
                "sack": pair(g, feat, "sack_rate", min_n=6),
                "pressure": pair(g, feat, "pressure_rate", min_n=6),
            }
            for pos, g in ol.groupby("nfl_position")
        }
        te = ol[ol.draft_year == 2025]
        report["holdout_2025"][feat] = {
            "sack": pair(te, feat, "sack_rate", min_n=6),
            "pressure": pair(te, feat, "pressure_rate", min_n=6),
        }

    # Attempt reliability for disp_1s and brake_drop.
    rel = {}
    for feat in ["disp_1s", "brake_drop", "time_to_2"]:
        pairs = []
        for nfl_id, g in events.groupby("nfl_id"):
            g = g.sort_values("attempt")
            vals = num(g[feat]).dropna().to_numpy()
            if len(vals) >= 2:
                pairs.append({"a": float(vals[0]), "b": float(vals[1])})
        rel[feat] = pair(pd.DataFrame(pairs), "a", "b") if pairs else {"n": 0, "rho": None, "p": None}
    report["attempt_reliability"] = rel

    with open(OUT / "pass_pro_mirror_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
