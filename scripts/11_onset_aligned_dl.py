"""Onset-aligned DL burst features. Hoop/pass-rush clocks include setup time."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "outputs"
RAW = ROOT / "data" / "processed"


def onset_features(tr: pd.DataFrame) -> dict:
    d = tr.sort_values("time")
    s = d["s"].to_numpy(dtype=float)
    if len(s) < 8:
        return {}
    # Burst onset: first time speed crosses 2.0 after the athlete has been slower.
    slow = np.where(s < 1.5)[0]
    start_search = int(slow[0]) if slow.size else 0
    hit = np.where(s[start_search:] >= 2.0)[0]
    onset = int(hit[0] + start_search) if hit.size else 0
    post = s[onset:]
    t = np.arange(len(post)) * 0.1

    def t_to(th):
        h = np.where(post >= th)[0]
        return float(h[0] * 0.1) if h.size else np.nan

    n10 = min(len(post), 11)
    sm = pd.Series(post, dtype=float).rolling(3, center=True, min_periods=1).mean().to_numpy()
    signed = np.gradient(sm, 0.1)
    return {
        "onset_frame": onset,
        "onset_time_to_4": t_to(4.0),
        "onset_time_to_5": t_to(5.0),
        "onset_time_to_6": t_to(6.0),
        "onset_burst_1s": float(np.nanmax(post[:n10]) - post[0]) if n10 else np.nan,
        "onset_peak_accel": float(np.nanmax(signed[: min(len(signed), 16)])) if len(signed) else np.nan,
        "onset_peak_speed_15": float(np.nanmax(post[: min(len(post), 16)])) if len(post) else np.nan,
        "drill_peak_speed": float(np.nanmax(s)),
    }


def main() -> None:
    tracking = pd.read_parquet(RAW / "combine_tracking.parquet")
    tracking = tracking[
        (tracking["entity_type"] == "PLAYER")
        & (tracking["drill_name"].isin(["RUN_THE_HOOP_DRILL", "PASS_RUSH_DRILL", "RUN_AND_CLUB_DRILL"]))
    ]
    rows = []
    for event_id, tr in tracking.groupby("event_id", sort=False):
        feat = onset_features(tr)
        if not feat:
            continue
        meta = tr.iloc[0]
        feat.update({"event_id": event_id, "nfl_id": int(meta.nfl_id), "drill_name": meta.drill_name, "attempt": int(meta.attempt)})
        rows.append(feat)
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / "dl_onset_events.csv", index=False)

    player = ev.groupby(["nfl_id", "drill_name"]).agg(
        onset_time_to_5=("onset_time_to_5", "min"),
        onset_time_to_4=("onset_time_to_4", "min"),
        onset_burst_1s=("onset_burst_1s", "max"),
        onset_peak_accel=("onset_peak_accel", "max"),
        onset_peak_speed_15=("onset_peak_speed_15", "max"),
    ).reset_index()
    wide = player.pivot(index="nfl_id", columns="drill_name")
    wide.columns = [f"{d}__{f}" for f, d in wide.columns]
    wide = wide.reset_index()

    dl = pd.read_csv(OUT / "dl_first_step_players.csv")
    df = dl.merge(wide, on="nfl_id", how="left")
    df.to_csv(OUT / "dl_onset_players.csv", index=False)
    sub = df[df["rush_snaps"].fillna(0) >= 40]

    report = {"n_events": int(len(ev)), "links": {}}
    pairs = [
        ("RUN_THE_HOOP_DRILL__onset_time_to_5", "mean_get_off"),
        ("RUN_THE_HOOP_DRILL__onset_burst_1s", "mean_get_off"),
        ("RUN_THE_HOOP_DRILL__onset_peak_accel", "quick_pressure_rate"),
        ("PASS_RUSH_DRILL__onset_time_to_5", "mean_get_off"),
        ("PASS_RUSH_DRILL__onset_burst_1s", "pressure_rate_def"),
        ("PASS_RUSH_DRILL__onset_peak_accel", "quick_pressure_rate"),
        ("PASS_RUSH_DRILL__onset_peak_speed_15", "pressure_rate_def"),
        ("RUN_THE_HOOP_DRILL__onset_time_to_5", "forty"),
        ("PASS_RUSH_DRILL__onset_time_to_5", "sunday_time_to_4"),
    ]
    for a, b in pairs:
        if a not in sub.columns:
            continue
        pair = sub[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) < 12:
            continue
        rho, p = spearmanr(pair[a], pair[b])
        report["links"][f"{a}__{b}"] = {"n": int(len(pair)), "rho": float(rho), "p": float(p)}

    # Increment of onset-aligned hoop time beyond forty.
    cols_base = ["forty", "combine_weight", "draft_overall_pick", "ngs_athleticism_score"]
    feat = "PASS_RUSH_DRILL__onset_peak_accel"
    use = sub[["quick_pressure_rate", feat] + cols_base].apply(pd.to_numeric, errors="coerce").dropna()
    if len(use) >= 20:
        y = use["quick_pressure_rate"]
        fit0 = sm.OLS(y, sm.add_constant(use[cols_base])).fit()
        fit1 = sm.OLS(y, sm.add_constant(use[cols_base + [feat]])).fit()
        report["quick_pressure_r2_base"] = float(fit0.rsquared)
        report["quick_pressure_r2_plus_onset_accel"] = float(fit1.rsquared)
        report["onset_accel_p"] = float(fit1.pvalues[feat])

    feat2 = "RUN_THE_HOOP_DRILL__onset_time_to_5"
    use2 = sub[["mean_get_off", feat2] + cols_base].apply(pd.to_numeric, errors="coerce").dropna()
    if len(use2) >= 20:
        y = use2["mean_get_off"]
        fit0 = sm.OLS(y, sm.add_constant(use2[cols_base])).fit()
        fit1 = sm.OLS(y, sm.add_constant(use2[cols_base + [feat2]])).fit()
        report["get_off_r2_base"] = float(fit0.rsquared)
        report["get_off_r2_plus_onset_hoop"] = float(fit1.rsquared)
        report["onset_hoop_p"] = float(fit1.pvalues[feat2])

    (OUT / "dl_onset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(ev.groupby("drill_name")[["onset_time_to_5", "onset_burst_1s", "onset_peak_accel"]].median())


if __name__ == "__main__":
    main()
