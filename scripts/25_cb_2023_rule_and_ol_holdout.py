"""Pre-specify a 2023 CB inclusion rule and push OL wave holdout checks."""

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
DRILL = "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"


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
    if s.empty:
        return None
    return float(s.quantile(0.75) - s.quantile(0.25))


def drill_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    event_rows = []
    for event_id, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        t = np.arange(len(s)) * 0.1
        step = np.hypot(np.diff(d.x.to_numpy(float)), np.diff(d.y.to_numpy(float)))
        event_rows.append(
            {
                "event_id": event_id,
                "nfl_id": int(d.nfl_id.iloc[0]),
                "draft_year": int(d.draft_year.iloc[0]),
                "attempt": int(d.attempt.iloc[0]),
                "n_frames": int(len(s)),
                "duration_s": float(t[-1]) if len(t) else np.nan,
                "speed_1_5": float(np.interp(1.5, t, s)) if t[-1] >= 1.5 else np.nan,
                "speed_2_0": float(np.interp(2.0, t, s)) if t[-1] >= 2.0 else np.nan,
                "speed_2_5": float(np.interp(2.5, t, s)) if t[-1] >= 2.5 else np.nan,
                "peak_speed": float(np.nanmax(s)),
                "speed_sd": float(np.nanstd(s)),
                "max_step": float(np.nanmax(step)) if step.size else np.nan,
                "zero_speed_share": float(np.mean(s < 0.2)),
            }
        )
    events = pd.DataFrame(event_rows)
    events = events.merge(players[["nfl_id", "nfl_position", "display_name"]], on="nfl_id", how="left")
    player = events.groupby(["nfl_id", "draft_year", "nfl_position"], as_index=False).agg(
        n_attempts=("event_id", "size"),
        speed_2_0=("speed_2_0", "mean"),
        speed_1_5=("speed_1_5", "mean"),
        duration_s=("duration_s", "median"),
        n_frames=("n_frames", "median"),
        max_step=("max_step", "max"),
    )
    return events, player


def ol_holdout() -> dict:
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    ol = wave.merge(outcomes.drop(columns=["draft_year"]), on="nfl_id", how="left")
    extra = [c for c in ["combine_weight", "arm_length", "ngs_athleticism_score", "forty"] if c not in ol.columns]
    if extra:
        ol = ol.merge(combine[["nfl_id"] + extra], on="nfl_id", how="left")
    ol["draft_pick"] = num(ol["draft_overall_pick"]).fillna(270)
    use = ol[ol.pass_block_snaps.fillna(0) >= 40].copy()
    controls = ["combine_weight", "draft_pick", "arm_length", "ngs_athleticism_score"]

    def fit_holdout(frame, y, extra):
        cols = ["draft_year", y] + controls + extra
        d = frame[cols].apply(num).dropna()
        tr = d[d.draft_year.isin([2023, 2024])]
        te = d[d.draft_year == 2025]
        out = {"n_train": int(len(tr)), "n_test": int(len(te)), "test_feature": pair(te, extra[0], y)}
        if len(tr) < 12 or len(te) < 6:
            return out
        for name, feats in [("base", controls), ("plus", controls + extra)]:
            fit = sm.OLS(tr[y], sm.add_constant(tr[feats], has_constant="add")).fit()
            pred = fit.predict(sm.add_constant(te[feats], has_constant="add"))
            rho, p = spearmanr(pred, te[y])
            out[name] = {"train_r2": float(fit.rsquared), "test_rho": float(rho), "test_p": float(p)}
        # snap-weighted train
        w = frame.loc[tr.index, "pass_block_snaps"] if "pass_block_snaps" in frame.columns else None
        return out

    # leave-one-year feature links
    years = {}
    for year, g in use.groupby("draft_year"):
        years[str(int(year))] = {
            "burst_sack": pair(g, "burst_1s", "sack_rate"),
            "burst_pressure": pair(g, "burst_1s", "pressure_rate"),
        }
    tackles = use[use.nfl_position == "T"]
    return {
        "ol40_n": int(len(use)),
        "years": years,
        "holdout_sack": fit_holdout(use, "sack_rate", ["burst_1s"]),
        "holdout_pressure": fit_holdout(use, "pressure_rate", ["burst_1s"]),
        "tackle_years": {
            str(int(year)): pair(g, "burst_1s", "sack_rate")
            for year, g in tackles.groupby("draft_year")
        },
        "pooled_burst_sack": pair(use, "burst_1s", "sack_rate"),
    }


def main() -> None:
    events, player = drill_audit()
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    sample = cb.merge(player.drop(columns=["draft_year", "nfl_position"]), on="nfl_id", how="left")

    year_meas = {}
    for year, g in events.groupby("draft_year"):
        year_meas[str(int(year))] = {
            "events": int(len(g)),
            "players": int(g.nfl_id.nunique()),
            "median_frames": float(g.n_frames.median()),
            "median_duration": float(g.duration_s.median()),
            "median_speed_2_0": float(g.speed_2_0.median()),
            "iqr_speed_2_0": iqr(g.speed_2_0),
            "attempts_gt1_players": int((g.groupby("nfl_id").size() > 1).sum()),
            "median_max_step": float(g.max_step.median()),
        }

    cb_year = {}
    for year, g in sample.groupby("draft_year"):
        cb_year[str(int(year))] = {
            "n": int(len(g)),
            "iqr_speed_2_0": iqr(g.speed_2_0),
            "iqr_time_to_5": iqr(g.time_to_5yds),
            "median_attempts": float(g.n_attempts.median()) if "n_attempts" in g else None,
            "speed_epa": pair(g, "speed_2_0", "coverage_epa"),
        }

    # Pre-specified measurement rules, written before looking at whether they rescue the claim.
    # Rule M1: include a class only if CB time-to-5 IQR >= 0.25 s.
    # Rule M2: include a class only if CB 2.0 s speed IQR >= 0.25 yd/s.
    # Rule M3: do not drop any class; require same sign in every class with n>=10.
    m1_years = [y for y, rec in cb_year.items() if rec["iqr_time_to_5"] is not None and rec["iqr_time_to_5"] >= 0.25]
    m2_years = [y for y, rec in cb_year.items() if rec["iqr_speed_2_0"] is not None and rec["iqr_speed_2_0"] >= 0.25]
    signs = {y: rec["speed_epa"]["rho"] for y, rec in cb_year.items()}
    m3_pass = all(r is not None and r > 0 for r in signs.values())

    def subset_link(years):
        sub = sample[sample.draft_year.astype(str).isin(years)]
        return {
            "years": years,
            "n": int(len(sub)),
            "speed_epa": pair(sub, "speed_2_0", "coverage_epa"),
            "t5_epa": pair(sub, "time_to_5yds", "coverage_epa"),
        }

    report = {
        "measurement_by_year_all_drill": year_meas,
        "cb_sample_by_year": cb_year,
        "rules": {
            "M1_t5_iqr_ge_0_25": {"included_years": m1_years, "link": subset_link(m1_years)},
            "M2_speed_iqr_ge_0_25": {"included_years": m2_years, "link": subset_link(m2_years)},
            "M3_require_same_sign_all_classes": {"signs": signs, "pass": bool(m3_pass)},
        },
        "ol": ol_holdout(),
    }
    report["decision"] = {
        "M1_included": m1_years,
        "M2_included": m2_years,
        "M3_pass": bool(m3_pass),
        "freeze": False,
        "rule": "M3: a CB pedal claim freezes only if 2023, 2024, and 2025 each keep the same EPA sign at n>=10. Dropping a class after seeing its outcome is not allowed.",
    }

    with open(OUT / "cb_2023_rule_ol_holdout_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
