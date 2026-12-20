"""Pre-specified PASS_RUSH_DROP clocks vs OL sack and pressure."""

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
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    end = min(onset + 10, n - 1)
    disp = float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan
    # First local peak: max speed before the clip midpoint, then redirect min.
    mid = max(onset + 5, n // 2)
    first = s[onset:mid]
    if len(first) >= 3:
        peak_i = int(np.nanargmax(first))
        first_peak = float(first[peak_i])
        after = s[onset + peak_i :]
        redirect_min = float(np.nanmin(after[:16])) if len(after) else np.nan
        brake_drop = float(first_peak - redirect_min) if np.isfinite(redirect_min) else np.nan
    else:
        first_peak, redirect_min, brake_drop = np.nan, np.nan, np.nan
    finish_peak = float(np.nanmax(s))
    finish_i = int(np.nanargmax(s))
    return {
        "disp_1s": disp,
        "first_peak": first_peak,
        "redirect_min": redirect_min,
        "brake_drop": brake_drop,
        "finish_peak": finish_peak,
        "time_to_finish_peak": finish_i * 0.1,
        "duration_s": (n - 1) * 0.1,
        "start_speed": float(s[0]),
    }


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == "PASS_RUSH_DROP")]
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
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    base = player.merge(players[["nfl_id", "display_name", "nfl_position"]], on="nfl_id")
    base = base.merge(outcomes[["nfl_id", "pass_block_snaps", "sack_rate", "pressure_rate"]], on="nfl_id", how="left")
    base = base.merge(combine[["nfl_id", "forty"]], on="nfl_id", how="left")
    base = base.merge(wave[["nfl_id", "burst_1s"]].rename(columns={"burst_1s": "wave_burst"}), on="nfl_id", how="left")
    ol = base[base.nfl_position.isin(OL_POS) & (base.pass_block_snaps.fillna(0) >= 40)].copy()

    clocks = ["disp_1s", "first_peak", "redirect_min", "brake_drop", "finish_peak"]
    report = {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "attempts_per_player": {str(int(k)): int(v) for k, v in events.groupby("nfl_id").size().value_counts().to_dict().items()},
        "clip": {
            str(int(y)): {
                "median_duration": float(events.loc[events.draft_year == y, "duration_s"].median()),
                "median_first_peak": float(events.loc[events.draft_year == y, "first_peak"].median()),
                "median_brake_drop": float(events.loc[events.draft_year == y, "brake_drop"].median()),
                "median_finish_peak": float(events.loc[events.draft_year == y, "finish_peak"].median()),
            }
            for y in sorted(events.draft_year.unique())
        },
        "n_ol40": int(len(ol)),
        "links": {},
        "years": {},
        "positions": {},
        "holdout_2025": {},
        "attempt_reliability": {},
        "independence": {},
    }
    for feat in clocks:
        report["links"][feat] = {
            "sack": pair(ol, feat, "sack_rate"),
            "pressure": pair(ol, feat, "pressure_rate"),
            "forty": pair(ol, feat, "forty"),
            "wave_burst": pair(ol, feat, "wave_burst"),
        }
        report["years"][feat] = {
            str(int(y)): {"sack": pair(g, feat, "sack_rate", min_n=6), "pressure": pair(g, feat, "pressure_rate", min_n=6)}
            for y, g in ol.groupby("draft_year")
        }
        report["positions"][feat] = {
            str(pos): {"sack": pair(g, feat, "sack_rate", min_n=6), "pressure": pair(g, feat, "pressure_rate", min_n=6)}
            for pos, g in ol.groupby("nfl_position")
        }
        te = ol[ol.draft_year == 2025]
        report["holdout_2025"][feat] = {"sack": pair(te, feat, "sack_rate", min_n=6), "pressure": pair(te, feat, "pressure_rate", min_n=6)}

    for feat in clocks:
        pairs = []
        for _, g in events.groupby("nfl_id"):
            g = g.sort_values("attempt")
            vals = num(g[feat]).dropna().to_numpy()
            if len(vals) >= 2:
                pairs.append({"a": float(vals[0]), "b": float(vals[1])})
        report["attempt_reliability"][feat] = pair(pd.DataFrame(pairs), "a", "b") if pairs else {"n": 0, "rho": None, "p": None}

    with open(OUT / "pass_rush_drop_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
