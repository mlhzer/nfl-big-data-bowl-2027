"""EDGE burst-window features. Hoop time-to-5 is a late-finish threshold, not first step."""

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

OUT = ROOT / "outputs"
PROC = ROOT / "data" / "processed"


def window_features(tr: pd.DataFrame) -> dict:
    d = tr.sort_values("time")
    s = d["s"].to_numpy(dtype=float)
    x = d["x"].to_numpy(dtype=float)
    y = d["y"].to_numpy(dtype=float)
    n = len(s)
    if n < 10:
        return {}
    step = np.clip(np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])), 0, 2)
    step[0] = 0.0
    dist = np.cumsum(step)

    def at_time(sec):
        i = min(n - 1, int(round(sec / 0.1)))
        return float(s[i])

    def peak_until(sec):
        i = min(n, int(round(sec / 0.1)) + 1)
        return float(np.nanmax(s[:i]))

    def time_to(th):
        hit = np.where(s >= th)[0]
        return float(hit[0] * 0.1) if hit.size else np.nan

    late = s[max(0, n - 16) :]
    sm = pd.Series(s, dtype=float).rolling(3, center=True, min_periods=1).mean().to_numpy()
    signed = np.gradient(sm, 0.1)
    return {
        "speed_1_5s": at_time(1.5),
        "speed_2_0s": at_time(2.0),
        "peak_first_2_5s": peak_until(2.5),
        "peak_first_3_0s": peak_until(3.0),
        "time_to_4": time_to(4.0),
        "time_to_5": time_to(5.0),
        "disp_2_0s": float(dist[min(n - 1, 20)]),
        "peak_accel_first_2s": float(np.nanmax(signed[: min(n, 21)])),
        "late_peak_speed": float(np.nanmax(late)),
        "drill_peak_speed": float(np.nanmax(s)),
        "reached_5_before_4s": bool(np.nanmax(s[: min(n, 41)]) >= 5.0),
    }


def spearman(df, a, b):
    pair = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 12 or pair[a].nunique() < 3:
        return {"n": int(len(pair)), "rho": None, "p": None}
    rho, p = spearmanr(pair[a], pair[b])
    return {"n": int(len(pair)), "rho": float(rho), "p": float(p)}


def ols_r2(df, y, cols):
    use = df[[y] + cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(use) < 15:
        return None
    fit = sm.OLS(use[y], sm.add_constant(use[cols], has_constant="add")).fit()
    return {
        "n": int(fit.nobs),
        "r2": float(fit.rsquared),
        "pvalues": {k: float(v) for k, v in fit.pvalues.items()},
    }


def holdout(df, y, base, extra):
    use = df[["draft_year", y] + base + extra].apply(pd.to_numeric, errors="coerce").dropna()
    tr = use[use["draft_year"].isin([2023, 2024])]
    te = use[use["draft_year"] == 2025]
    out = {"n_train": int(len(tr)), "n_test": int(len(te))}
    if len(tr) < 12 or len(te) < 6:
        return out
    for name, cols in [("base", base), ("plus", base + extra)]:
        fit = sm.OLS(tr[y], sm.add_constant(tr[cols], has_constant="add")).fit()
        pred = fit.predict(sm.add_constant(te[cols], has_constant="add"))
        rho, p = spearmanr(pred, te[y])
        out[name] = {"train_r2": float(fit.rsquared), "test_rho": float(rho), "test_p": float(p)}
    return out


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking["entity_type"] == "PLAYER")
        & (tracking["drill_name"].isin(["RUN_THE_HOOP_DRILL", "PASS_RUSH_DRILL"]))
    ]
    rows = []
    for event_id, tr in tracking.groupby("event_id", sort=False):
        feat = window_features(tr)
        if not feat:
            continue
        meta = tr.iloc[0]
        feat.update(
            {
                "event_id": event_id,
                "nfl_id": int(meta["nfl_id"]),
                "drill_name": meta["drill_name"],
                "attempt": int(meta["attempt"]),
            }
        )
        rows.append(feat)
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / "dl_burst_window_events.csv", index=False)

    agg = (
        ev.groupby(["nfl_id", "drill_name"])
        .agg(
            peak_first_3_0s=("peak_first_3_0s", "max"),
            peak_first_2_5s=("peak_first_2_5s", "max"),
            speed_2_0s=("speed_2_0s", "max"),
            time_to_4=("time_to_4", "min"),
            time_to_5=("time_to_5", "min"),
            disp_2_0s=("disp_2_0s", "max"),
            peak_accel_first_2s=("peak_accel_first_2s", "max"),
            late_peak_speed=("late_peak_speed", "max"),
            drill_peak_speed=("drill_peak_speed", "max"),
            reached_5_before_4s=("reached_5_before_4s", "max"),
        )
        .reset_index()
    )
    wide = agg.pivot(index="nfl_id", columns="drill_name")
    wide.columns = [f"{d}__{f}" for f, d in wide.columns]
    wide = wide.reset_index()

    base = pd.read_csv(OUT / "dl_first_step_players.csv")
    df = base.merge(wide, on="nfl_id", how="left")
    df.to_csv(OUT / "dl_burst_window_players.csv", index=False)

    edge = df[df["nfl_position"].isin(["DE", "OLB"]) & (df["rush_snaps"].fillna(0) >= 40)].copy()
    incoom = edge["display_name"].eq("Thomas Incoom")

    report = {
        "audit": {
            "hoop_time_to_5_median_all_dl": float(ev.loc[ev.drill_name.eq("RUN_THE_HOOP_DRILL"), "time_to_5"].median()),
            "hoop_reached_5_before_4s_n": int(
                ev.loc[ev.drill_name.eq("RUN_THE_HOOP_DRILL"), "reached_5_before_4s"].sum()
            ),
            "incoom_note": "Incoom reaches 5.12 yd/s at 2.5s during the hoop, then decelerates. Trace is continuous; he is an early-speed outlier, not a teleport.",
        },
        "edge_n": int(len(edge)),
        "links": {},
        "links_drop_incoom": {},
        "models": {},
        "holdout": {},
    }

    feats = [
        "RUN_THE_HOOP_DRILL__peak_first_3_0s",
        "RUN_THE_HOOP_DRILL__speed_2_0s",
        "RUN_THE_HOOP_DRILL__time_to_4",
        "RUN_THE_HOOP_DRILL__late_peak_speed",
        "RUN_THE_HOOP_DRILL__drill_peak_speed",
        "PASS_RUSH_DRILL__time_to_5",
        "PASS_RUSH_DRILL__speed_2_0s",
        "PASS_RUSH_DRILL__peak_accel_first_2s",
        "PASS_RUSH_DRILL__disp_2_0s",
        "PASS_RUSH_DRILL__drill_peak_speed",
        "forty",
        "sunday_disp_1s",
    ]
    outs = ["mean_get_off", "quick_pressure_rate", "pressure_rate_def", "sunday_disp_1s"]
    for f in feats:
        for o in outs:
            if f == o or f not in edge.columns or o not in edge.columns:
                continue
            report["links"][f"{f}__{o}"] = spearman(edge, f, o)
            report["links_drop_incoom"][f"{f}__{o}"] = spearman(edge.loc[~incoom], f, o)

    controls = ["forty", "combine_weight", "draft_overall_pick"]
    candidates = [
        ("mean_get_off", "RUN_THE_HOOP_DRILL__peak_first_3_0s"),
        ("mean_get_off", "RUN_THE_HOOP_DRILL__late_peak_speed"),
        ("mean_get_off", "PASS_RUSH_DRILL__time_to_5"),
        ("pressure_rate_def", "RUN_THE_HOOP_DRILL__peak_first_3_0s"),
        ("quick_pressure_rate", "PASS_RUSH_DRILL__peak_accel_first_2s"),
        ("sunday_disp_1s", "RUN_THE_HOOP_DRILL__peak_first_3_0s"),
        ("sunday_disp_1s", "PASS_RUSH_DRILL__disp_2_0s"),
    ]
    for y, feat in candidates:
        report["models"][f"{y}__base"] = ols_r2(edge, y, controls)
        report["models"][f"{y}__plus__{feat}"] = ols_r2(edge, y, controls + [feat])
        report["holdout"][f"{y}__{feat}"] = holdout(edge, y, controls, [feat])

    # Rank surviving EDGE links by p-value.
    ranked = []
    for k, v in report["links"].items():
        if v["p"] is not None:
            ranked.append({"link": k, **v})
    ranked = sorted(ranked, key=lambda r: r["p"])
    report["top_links"] = ranked[:20]

    (OUT / "edge_burst_window_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"audit": report["audit"], "edge_n": report["edge_n"], "top_links": report["top_links"][:12], "models": report["models"], "holdout": report["holdout"]}, indent=2))


if __name__ == "__main__":
    main()
