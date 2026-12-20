"""Screen Combine tracking features against Sunday outcomes."""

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

from bdb2027.positions import group_combine_position

OUT = ROOT / "outputs"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

MIN_N = 25

OUTCOMES = {
    "WR": [
        ("mean_sep", 1, "targets", 20),
        ("break_mean_sep", 1, "break_targets", 12),
        ("catch_rate", 1, "targets", 20),
        ("yds_per_target", 1, "targets", 20),
        ("target_epa", 1, "targets", 20),
        ("career_games_started", 1, "reg_snaps", 1),
    ],
    "TE": [
        ("mean_sep", 1, "targets", 12),
        ("catch_rate", 1, "targets", 12),
        ("yds_per_target", 1, "targets", 12),
        ("career_games_started", 1, "reg_snaps", 1),
    ],
    "DB": [
        ("man_rate", 1, "coverage_snaps", 40),
        ("tackle_rate", 1, "coverage_snaps", 40),
        ("def_epa", -1, "coverage_snaps", 40),
        ("career_games_started", 1, "reg_snaps", 1),
        ("career_defensive_snaps", 1, "reg_snaps", 1),
    ],
    "OL": [
        ("pressure_rate", -1, "pass_block_snaps", 40),
        ("sack_rate", -1, "pass_block_snaps", 40),
        ("mean_peak_pressure_prob", -1, "pass_block_snaps", 40),
        ("mean_time_to_pressure_allowed", 1, "pass_block_snaps", 40),
        ("career_games_started", 1, "reg_snaps", 1),
    ],
    "DL": [
        ("mean_get_off", -1, "rush_snaps", 40),
        ("pressure_rate_def", 1, "rush_snaps", 40),
        ("quick_pressure_rate", 1, "rush_snaps", 40),
        ("sack_rate_def", 1, "rush_snaps", 40),
        ("mean_time_to_pressure", -1, "rush_snaps", 20),
        ("career_games_started", 1, "reg_snaps", 1),
    ],
}

BASELINE = ["forty", "ten_yd_split", "combine_weight", "combine_height", "draft_overall_pick", "ngs_athleticism_score"]


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    if sd == 0 or np.isnan(sd):
        return s * 0
    return (s - s.mean()) / sd


def residualize(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    df = pd.concat([y, X], axis=1).dropna()
    if len(df) < 12:
        return pd.Series(np.nan, index=y.index)
    yy = df.iloc[:, 0]
    xx = sm.add_constant(df.iloc[:, 1:], has_constant="add")
    try:
        fit = sm.OLS(yy, xx).fit()
    except Exception:
        return pd.Series(np.nan, index=y.index)
    resid = pd.Series(np.nan, index=y.index)
    resid.loc[df.index] = fit.resid
    return resid


def feature_cols(df: pd.DataFrame) -> list[str]:
    skip = set(BASELINE) | {
        "nfl_id",
        "draft_year",
        "display_name",
        "nfl_position",
        "birth_date",
        "college_name",
        "college_conference",
        "draft_round",
        "draft_pick_within_round",
        "combine_position",
        "pos_group",
        "hand_size",
        "arm_length",
        "wing_span",
        "vertical",
        "broad_jump",
        "three_cone",
        "short_shuttle",
        "bench_reps",
        "ngs_college_production_score",
        "ngs_final_score",
        "targets",
        "catch_rate",
        "rec_yards",
        "yds_per_target",
        "mean_sep",
        "mean_yac",
        "mean_cushion",
        "target_epa",
        "break_targets",
        "break_mean_sep",
        "break_catch_rate",
        "break_epa",
        "routes_run",
        "route_mean_sep",
        "pass_block_snaps",
        "pressure_rate",
        "sack_rate",
        "mean_peak_pressure_prob",
        "mean_time_to_pressure_allowed",
        "mean_dropback",
        "rush_snaps",
        "mean_get_off",
        "pressure_rate_def",
        "quick_pressure_rate",
        "sack_rate_def",
        "mean_time_to_pressure",
        "mean_time_to_hurry",
        "coverage_snaps",
        "man_rate",
        "def_epa",
        "tackle_rate",
        "reg_snaps",
        "reg_games",
        "mean_epa",
        "career_offensive_snaps",
        "career_defensive_snaps",
        "career_special_teams_snaps",
        "career_games_active",
        "career_games_started",
        "ap_all_pro_1st_team",
        "ap_all_pro_2nd_team",
        "pro_bowl_original_ballot",
        "season",
    }
    cols = []
    for c in df.columns:
        if c in skip:
            continue
        if "__" not in c:
            continue
        if df[c].dtype.kind in "fc" and df[c].notna().sum() >= MIN_N:
            cols.append(c)
    return cols


def screen_group(df: pd.DataFrame, group: str) -> pd.DataFrame:
    rows = []
    feats = feature_cols(df)
    for outcome, sign, count_col, min_count in OUTCOMES[group]:
        if outcome not in df.columns:
            continue
        sub = df.copy()
        if count_col in sub.columns:
            sub = sub[sub[count_col].fillna(0) >= min_count]
        sub = sub[sub[outcome].notna()]
        if len(sub) < MIN_N:
            continue
        y = pd.to_numeric(sub[outcome], errors="coerce") * sign  # higher is better after sign flip
        for feat in feats:
            x = pd.to_numeric(sub[feat], errors="coerce")
            pair = pd.concat([x, y], axis=1).dropna()
            if len(pair) < MIN_N or pair.iloc[:, 0].nunique() < 3 or pair.iloc[:, 1].nunique() < 3:
                continue
            rho, p = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            # Incremental: residual of outcome after stopwatch/size/draft vs feature.
            base_cols = [c for c in BASELINE if c in sub.columns]
            y_resid = residualize(y, sub[base_cols].apply(pd.to_numeric, errors="coerce"))
            x_resid = residualize(x, sub[base_cols].apply(pd.to_numeric, errors="coerce"))
            pair2 = pd.concat([x_resid, y_resid], axis=1).dropna()
            if len(pair2) >= MIN_N:
                rho_inc, p_inc = spearmanr(pair2.iloc[:, 0], pair2.iloc[:, 1])
            else:
                rho_inc, p_inc = (np.nan, np.nan)
            rows.append(
                {
                    "pos_group": group,
                    "outcome": outcome,
                    "higher_better_sign": sign,
                    "feature": feat,
                    "n": int(len(pair)),
                    "spearman": float(rho) if rho == rho else np.nan,
                    "p": float(p) if p == p else np.nan,
                    "spearman_incremental": float(rho_inc) if rho_inc == rho_inc else np.nan,
                    "p_incremental": float(p_inc) if p_inc == p_inc else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    feat = pd.read_parquet(OUT / "combine_player_features.parquet")
    outc = pd.read_parquet(OUT / "player_outcomes.parquet")
    df = feat.merge(outc.drop(columns=[c for c in outc.columns if c in feat.columns and c != "nfl_id"]), on="nfl_id", how="left")
    df["pos_group"] = df["combine_position"].astype(str)
    df["draft_overall_pick"] = pd.to_numeric(df["draft_overall_pick"], errors="coerce").fillna(270.0)
    for c in BASELINE:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Sanity: tracking forty vs stopwatch.
    sanity = {}
    if "FORTY_YARD_DASH__forty_peak_speed__best" in df.columns:
        pair = df[["forty", "FORTY_YARD_DASH__forty_peak_speed__best", "FORTY_YARD_DASH__forty_time_to_40yd__best"]].dropna()
        sanity["n_forty"] = int(len(pair))
        sanity["corr_forty_vs_peak_speed"] = float(pair["forty"].corr(pair["FORTY_YARD_DASH__forty_peak_speed__best"]))
        sanity["corr_forty_vs_track_time40"] = float(pair["forty"].corr(pair["FORTY_YARD_DASH__forty_time_to_40yd__best"]))

    tables = []
    for group in ["WR", "TE", "DB", "OL", "DL"]:
        gdf = df[df["pos_group"] == group]
        print(group, "players", len(gdf))
        tables.append(screen_group(gdf, group))
    screen = pd.concat(tables, ignore_index=True)
    screen["abs_inc"] = screen["spearman_incremental"].abs()
    # Benjamini-Hochberg within the full screen.
    p = screen["p_incremental"].to_numpy(dtype=float)
    order = np.argsort(np.where(np.isnan(p), 1.0, p))
    ranked = np.empty_like(p)
    m = np.isfinite(p).sum()
    q = np.full_like(p, np.nan)
    if m:
        prev = 1.0
        for rank, idx in enumerate(order[::-1], start=1):
            # walk from largest p to smallest
            pass
        finite_idx = np.where(np.isfinite(p))[0]
        finite_p = p[finite_idx]
        order = np.argsort(finite_p)
        ranked_p = finite_p[order]
        q_vals = ranked_p * m / (np.arange(1, m + 1))
        q_vals = np.minimum.accumulate(q_vals[::-1])[::-1]
        q_vals = np.clip(q_vals, 0, 1)
        q[finite_idx[order]] = q_vals
    screen["q_incremental"] = q
    screen = screen.sort_values(["pos_group", "abs_inc"], ascending=[True, False])
    screen.to_csv(OUT / "linkage_screen.csv", index=False)

    top = (
        screen.dropna(subset=["spearman_incremental"])
        .sort_values("abs_inc", ascending=False)
        .groupby(["pos_group", "outcome"], as_index=False)
        .head(8)
    )
    top.to_csv(OUT / "linkage_screen_top.csv", index=False)

    summary = {
        "sanity": sanity,
        "n_tests": int(len(screen)),
        "n_incremental_p05": int((screen["p_incremental"] < 0.05).sum()),
        "best": top.head(25).to_dict(orient="records"),
    }
    (OUT / "linkage_screen_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(sanity, indent=2))
    print("tests", len(screen), "inc p<0.05", summary["n_incremental_p05"])
    print(top.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
