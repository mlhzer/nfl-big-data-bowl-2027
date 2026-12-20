"""Corner-only 45-degree transition models, increment, and holdout."""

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


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=10):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual(df, feat, y, controls):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < 15:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def ols_pack(df, y, cols):
    use = df[[y] + cols].apply(num).dropna()
    if len(use) < 15:
        return None
    fit = sm.OLS(use[y], sm.add_constant(use[cols], has_constant="add")).fit()
    return {"n": int(fit.nobs), "r2": float(fit.rsquared), "pvalues": {k: float(v) for k, v in fit.pvalues.items()}}


def holdout(df, y, base, extra):
    use = df[["draft_year", y] + base + extra].apply(num).dropna()
    tr = use[use.draft_year.isin([2023, 2024])]
    te = use[use.draft_year == 2025]
    out = {"n_train": int(len(tr)), "n_test": int(len(te)), "test_feature": pair(te, extra[0], y, min_n=6)}
    if len(tr) < 12 or len(te) < 6:
        return out
    for name, cols in [("base", base), ("plus", base + extra)]:
        fit = sm.OLS(tr[y], sm.add_constant(tr[cols], has_constant="add")).fit()
        pred = fit.predict(sm.add_constant(te[cols], has_constant="add"))
        rho, p = spearmanr(pred, te[y])
        out[name] = {"train_r2": float(fit.rsquared), "test_rho": float(rho), "test_p": float(p)}
    return out


def main() -> None:
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    db_out = pd.read_csv(OUT / "db_coverage_players.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    feat = (
        events[events.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"]
        .groupby("nfl_id")[["time_to_5yds", "peak_speed", "burst_1s"]]
        .mean()
        .reset_index()
    )
    base = players.merge(combine, on=["nfl_id", "draft_year"], how="left").merge(db_out, on="nfl_id").merge(feat, on="nfl_id")
    cb = base[(base.nfl_position == "CB") & (base.cov_pass_snaps.fillna(0) >= 40)].copy()
    cb["draft_pick"] = num(cb["draft_overall_pick"]).fillna(270)
    controls = ["forty", "combine_weight", "combine_height", "draft_pick"]

    report = {
        "n": int(len(cb)),
        "links": {
            "t5_epa": pair(cb, "time_to_5yds", "coverage_epa"),
            "t5_comp": pair(cb, "time_to_5yds", "completion_allowed"),
            "t5_man_comp": pair(cb, "time_to_5yds", "man_completion_allowed"),
            "t5_forty": pair(cb, "time_to_5yds", "forty"),
            "forty_epa": pair(cb, "forty", "coverage_epa"),
            "peak_epa": pair(cb, "peak_speed", "coverage_epa"),
        },
        "increment": {
            "epa": residual(cb, "time_to_5yds", "coverage_epa", controls),
            "comp": residual(cb, "time_to_5yds", "completion_allowed", controls),
            "man_comp": residual(cb, "time_to_5yds", "man_completion_allowed", controls),
        },
        "models": {
            "epa_base": ols_pack(cb, "coverage_epa", controls),
            "epa_plus": ols_pack(cb, "coverage_epa", controls + ["time_to_5yds"]),
        },
        "holdout_epa": holdout(cb, "coverage_epa", controls, ["time_to_5yds"]),
        "years": {},
    }
    for year, g in cb.groupby("draft_year"):
        report["years"][str(int(year))] = {
            "epa": pair(g, "time_to_5yds", "coverage_epa", min_n=6),
            "comp": pair(g, "time_to_5yds", "completion_allowed", min_n=6),
        }

    # Leave-one-out on pooled CB EPA link.
    loo = []
    for i, row in cb.iterrows():
        sub = cb.drop(i)
        rec = pair(sub, "time_to_5yds", "coverage_epa")
        loo.append(rec["rho"])
    report["loo_epa_rho_min"] = float(np.nanmin(loo))
    report["loo_epa_rho_max"] = float(np.nanmax(loo))

    board = cb[
        ["nfl_id", "display_name", "draft_year", "cov_pass_snaps", "time_to_5yds", "forty", "coverage_epa", "completion_allowed", "man_completion_allowed"]
    ].sort_values("coverage_epa")
    board.to_csv(OUT / "cb_transition_players.csv", index=False)
    with open(OUT / "cb_transition_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(board.head(8).to_string(index=False))
    print("--- worst epa ---")
    print(board.tail(6).to_string(index=False))


if __name__ == "__main__":
    main()
