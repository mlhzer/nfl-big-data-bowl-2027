"""Diagnose the 2024 tackle miss and short 2024 CB clips."""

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


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def iqr(s):
    s = num(s).dropna()
    return float(s.quantile(0.75) - s.quantile(0.25)) if len(s) else None


def tackle_diagnosis() -> dict:
    tackles = pd.read_csv(OUT / "tackle_wave_players.csv")
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    extra = [c for c in wave.columns if c not in tackles.columns or c == "nfl_id"]
    t = tackles.merge(wave[extra], on="nfl_id", how="left")
    out = {"by_year": {}, "loo_2024": []}
    for year, g in t.groupby("draft_year"):
        out["by_year"][str(int(year))] = {
            "n": int(len(g)),
            "burst_iqr": iqr(g.burst_1s),
            "sack_iqr": iqr(g.sack_rate),
            "pressure_iqr": iqr(g.pressure_rate),
            "median_snaps": float(g.pass_block_snaps.median()),
            "burst_sack": pair(g, "burst_1s", "sack_rate"),
            "burst_pressure": pair(g, "burst_1s", "pressure_rate"),
            "burst_peakprob": pair(g, "burst_1s", "sunday_pass_disp_1s"),
            "median_burst_start_speed": float(g.burst_speed_at_start.median()) if "burst_speed_at_start" in g else None,
            "median_duration": float(g.duration_s.median()) if "duration_s" in g else None,
        }
    y = t[t.draft_year == 2024]
    for i, row in y.iterrows():
        sub = y.drop(i)
        rec = pair(sub, "burst_1s", "sack_rate")
        rec["dropped"] = row["display_name"]
        out["loo_2024"].append(rec)
    # High-snap 2024 tackles
    out["y2024_snaps_ge_400"] = pair(y[y.pass_block_snaps >= 400], "burst_1s", "sack_rate")
    out["y2024_pressure"] = pair(y, "burst_1s", "pressure_rate")
    out["board_2024"] = y.sort_values("burst_1s")[
        ["display_name", "burst_1s", "sack_rate", "pressure_rate", "pass_block_snaps", "forty"]
    ].to_dict(orient="records")
    return out


def cb_clip_diagnosis() -> dict:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION")
    ]
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    rows = []
    for event_id, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        t = np.arange(len(s)) * 0.1
        hit5 = np.where(s >= 5.0)[0]
        # transition proxy: first heading-like slowdown after 2.5s, or clip end
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "draft_year": int(d.draft_year.iloc[0]),
                "n_frames": int(len(s)),
                "duration_s": float(t[-1]),
                "reached_5": bool(hit5.size),
                "time_to_5": float(hit5[0] * 0.1) if hit5.size else np.nan,
                "speed_2_0": float(np.interp(2.0, t, s)) if t[-1] >= 2.0 else np.nan,
                "clip_covers_3s": bool(t[-1] >= 3.0),
                "clip_covers_5s": bool(t[-1] >= 5.0),
                "end_speed": float(s[-1]),
                "peak_after_3s": float(np.nanmax(s[t >= 3.0])) if np.any(t >= 3.0) else np.nan,
            }
        )
    ev = pd.DataFrame(rows)
    player = ev.groupby("nfl_id").agg(
        duration_s=("duration_s", "median"),
        clip_covers_5s=("clip_covers_5s", "mean"),
        speed_2_0=("speed_2_0", "mean"),
        peak_after_3s=("peak_after_3s", "mean"),
    ).reset_index()
    sample = cb.merge(player, on="nfl_id", how="left")
    by_year = {}
    for year, g in ev.groupby("draft_year"):
        by_year[str(int(year))] = {
            "events": int(len(g)),
            "median_duration": float(g.duration_s.median()),
            "share_covers_3s": float(g.clip_covers_3s.mean()),
            "share_covers_5s": float(g.clip_covers_5s.mean()),
            "share_reached_5": float(g.reached_5.mean()),
            "median_end_speed": float(g.end_speed.median()),
        }
    # Does 2024 CB link survive on clips that cover 5s? All 2024 sample clips?
    y2024 = sample[sample.draft_year == 2024]
    return {
        "drill_by_year": by_year,
        "cb_sample_duration": {
            str(int(year)): {
                "n": int(len(g)),
                "median_duration": float(g.duration_s.median()),
                "share_covers_5s": float(g.clip_covers_5s.mean()),
            }
            for year, g in sample.groupby("draft_year")
        },
        "y2024_speed_epa": pair(y2024, "speed_2_0", "coverage_epa"),
        "y2024_duration_vs_epa": pair(y2024, "duration_s", "coverage_epa"),
        "y2024_duration_vs_speed": pair(y2024, "duration_s", "speed_2_0"),
    }


def all_class_sign_scan() -> dict:
    """Scan a small pre-specified set for metrics whose sign agrees in every class."""
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    ol = wave.merge(outcomes.drop(columns=["draft_year"]), on="nfl_id", how="left")
    ol = ol[ol.pass_block_snaps.fillna(0) >= 40]
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    specs = []
    for feat, outcome, frame, label in [
        ("burst_1s", "sack_rate", ol, "OL burst vs sack"),
        ("burst_1s", "pressure_rate", ol, "OL burst vs pressure"),
        ("time_to_5yds", "coverage_epa", cb, "CB time-to-5 vs EPA"),
    ]:
        signs = {}
        ok = True
        for year, g in frame.groupby("draft_year"):
            rec = pair(g, feat, outcome)
            signs[str(int(year))] = rec
            if rec["rho"] is None:
                ok = False
            elif label.startswith("OL") and rec["rho"] >= 0:
                ok = False
            elif label.startswith("CB") and rec["rho"] >= 0:
                ok = False
        specs.append({"label": label, "signs": signs, "same_expected_sign": ok})
    return {"specs": specs}


def main() -> None:
    report = {
        "tackles": tackle_diagnosis(),
        "cb_clips": cb_clip_diagnosis(),
        "all_class_sign": all_class_sign_scan(),
    }
    with open(OUT / "y2024_diagnosis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({
        "tackle_years": report["tackles"]["by_year"],
        "y2024_snaps_ge_400": report["tackles"]["y2024_snaps_ge_400"],
        "y2024_pressure": report["tackles"]["y2024_pressure"],
        "cb_clips": report["cb_clips"],
        "all_class_sign": report["all_class_sign"],
        "board_2024": report["tackles"]["board_2024"],
        "loo_2024_rho_range": [
            min(r["rho"] for r in report["tackles"]["loo_2024"] if r["rho"] is not None),
            max(r["rho"] for r in report["tackles"]["loo_2024"] if r["rho"] is not None),
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
