"""WR/TE/DB role-filtered drill screens with increment over forty and size."""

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

ROLE_OUTCOMES = {
    "WR": [("mean_sep", 20, "targets"), ("break_mean_sep", 12, "break_targets"), ("catch_rate", 20, "targets"), ("yds_per_target", 20, "targets")],
    "TE": [("mean_sep", 12, "targets"), ("catch_rate", 12, "targets")],
    "DB": [("def_epa", 40, "coverage_snaps"), ("tackle_rate", 40, "coverage_snaps")],
}

FEATS = [
    "peak_speed",
    "burst_1s",
    "peak_accel",
    "time_to_5yds",
    "brake_peak",
    "reaccel_peak",
    "min_speed_cod",
    "speed_drop_cod",
    "burst_after_cod",
    "path_efficiency",
    "forty_peak_speed",
    "forty_time_to_10yd",
]


def num(s):
    return pd.to_numeric(s, errors="coerce")


def residualize(y, X):
    df = pd.concat([y, X], axis=1).dropna()
    out = pd.Series(np.nan, index=y.index)
    if len(df) < 15:
        return out
    fit = sm.OLS(df.iloc[:, 0], sm.add_constant(df.iloc[:, 1:], has_constant="add")).fit()
    out.loc[df.index] = fit.resid
    return out


def role_of(row) -> str:
    comb = str(row.get("combine_position", ""))
    if comb in {"WR", "TE", "DB"}:
        return comb
    return "OTHER"


def main() -> None:
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    players = pd.read_parquet(OUT / "combine_player_features.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    base = players.merge(
        outcomes.drop(columns=[c for c in outcomes.columns if c in players.columns and c != "nfl_id"]),
        on="nfl_id",
        how="left",
    )
    base["role"] = base.apply(role_of, axis=1)
    base["draft_pick"] = num(base.get("draft_overall_pick", pd.Series(index=base.index))).fillna(270)
    controls = ["forty", "combine_weight", "combine_height", "draft_pick"]

    rows = []
    for drill, ev in events.groupby("drill_name"):
        agg = ev.groupby("nfl_id")[[c for c in FEATS if c in ev.columns]].mean()
        merged = base.merge(agg, on="nfl_id", how="inner")
        for role, specs in ROLE_OUTCOMES.items():
            sub = merged[merged["role"] == role]
            for outcome, min_n, count_col in specs:
                use = sub[sub[count_col].fillna(0) >= min_n].copy()
                if outcome not in use.columns:
                    continue
                y = num(use[outcome])
                for feat in FEATS:
                    if feat not in use.columns:
                        continue
                    x = num(use[feat])
                    pair = pd.concat([x, y], axis=1).dropna()
                    if len(pair) < 18 or pair.iloc[:, 0].nunique() < 3:
                        continue
                    rho, p = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
                    rec = {
                        "role": role,
                        "drill": drill,
                        "feature": feat,
                        "outcome": outcome,
                        "n": int(len(pair)),
                        "spearman": float(rho),
                        "p": float(p),
                    }
                    ctrl = use[controls].apply(num)
                    rx = residualize(x, ctrl)
                    ry = residualize(y, ctrl)
                    rpair = pd.concat([rx, ry], axis=1).dropna()
                    if len(rpair) >= 15:
                        irho, ip = spearmanr(rpair.iloc[:, 0], rpair.iloc[:, 1])
                        rec["spearman_inc"] = float(irho)
                        rec["p_inc"] = float(ip)
                        rec["n_inc"] = int(len(rpair))
                    else:
                        rec["spearman_inc"] = None
                        rec["p_inc"] = None
                        rec["n_inc"] = int(len(rpair))
                    # 2025 holdout rank of feature vs outcome
                    te = use[use["draft_year"] == 2025]
                    tpair = pd.concat([num(te[feat]), num(te[outcome])], axis=1).dropna()
                    if len(tpair) >= 8 and tpair.iloc[:, 0].nunique() >= 3:
                        trho, tp = spearmanr(tpair.iloc[:, 0], tpair.iloc[:, 1])
                        rec["holdout_2025_rho"] = float(trho)
                        rec["holdout_2025_p"] = float(tp)
                        rec["holdout_2025_n"] = int(len(tpair))
                    rows.append(rec)

    res = pd.DataFrame(rows)
    res = res.sort_values(["p_inc", "p"], na_position="last")
    res.to_csv(OUT / "skill_role_increment.csv", index=False)
    top = res[res["p_inc"].notna() & (res["p_inc"] < 0.05)].head(40)
    top.to_json(OUT / "skill_role_increment_top.json", orient="records", indent=2)
    print("rows", len(res), "inc p<0.05", int((res["p_inc"] < 0.05).sum()) if "p_inc" in res else 0)
    print(top.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
