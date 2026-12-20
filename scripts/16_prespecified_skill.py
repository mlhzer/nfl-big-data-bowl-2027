"""Pre-specified DB transition and WR break features vs Sunday outcomes."""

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


def smooth(s):
    return pd.Series(s, dtype=float).rolling(3, center=True, min_periods=1).mean().to_numpy()


def heading_delta(direc):
    raw = np.diff(direc)
    return np.abs((raw + 180.0) % 360.0 - 180.0)


def db_transition_features(tr: pd.DataFrame) -> dict:
    d = tr.sort_values("time")
    s = d["s"].to_numpy(dtype=float)
    direc = d["dir"].to_numpy(dtype=float)
    t = np.arange(len(s)) * 0.1
    smv = smooth(s)
    # Pedal window: first 2.5s or until a large heading change after 1.2s.
    delta = heading_delta(direc)
    trans = None
    for i in range(12, len(s) - 3):
        if smv[i] >= 1.5 and delta[i - 1] >= 25:
            trans = i
            break
    if trans is None:
        trans = min(len(s) - 2, 25)
    pedal = slice(0, trans + 1)
    post = slice(trans, len(s))
    plant_speed = float(np.nanmin(smv[max(0, trans - 3) : min(len(smv), trans + 4)]))
    post_peak = float(np.nanmax(smv[post])) if post.stop - post.start else np.nan
    # time from transition to +2 yd/s
    recover = np.nan
    if trans < len(smv) - 1:
        hit = np.where(smv[trans:] >= plant_speed + 2.0)[0]
        recover = float(hit[0] * 0.1) if hit.size else np.nan
    return {
        "pedal_peak": float(np.nanmax(smv[pedal])),
        "pedal_mean": float(np.nanmean(smv[pedal])),
        "transition_s": float(t[trans]),
        "plant_speed": plant_speed,
        "post_peak": post_peak,
        "transition_burst": post_peak - plant_speed if np.isfinite(post_peak) else np.nan,
        "recover_2yds": recover,
        "peak_speed": float(np.nanmax(s)),
    }


def wr_break_features(tr: pd.DataFrame) -> dict:
    """Detect the first stem-then-plant, ignoring late post-route clip tails."""
    d = tr.sort_values("time")
    s = d["s"].to_numpy(dtype=float)
    x = d["x"].to_numpy(dtype=float)
    y = d["y"].to_numpy(dtype=float)
    t = np.arange(len(s)) * 0.1
    smv = smooth(s)
    a = np.gradient(smv, 0.1)
    # Stem peak: fastest point in the first 3.2 s, when the route is still vertical.
    stem_hi = min(len(smv), 33)
    stem_i = int(np.nanargmax(smv[:stem_hi])) if stem_hi else 0
    # Plant: first speed trough after the stem, before any late extra running.
    search_end = min(len(smv), stem_i + 25)
    if search_end <= stem_i + 2:
        br = min(len(smv) - 1, stem_i + 1)
    else:
        br = int(np.nanargmin(smv[stem_i:search_end]) + stem_i)
    stem = slice(0, br + 1)
    after_end = min(len(smv), br + 16)
    after = slice(br, after_end)
    step = np.clip(np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])), 0, 2)
    step[0] = 0
    dist = np.cumsum(step)
    # Path efficiency on the route window only, not a long 2025 tail.
    route_end = min(len(x) - 1, br + 15)
    net = float(np.hypot(x[route_end] - x[0], y[route_end] - y[0]))
    plen = float(dist[route_end])
    brake_window = a[max(stem_i, br - 10) : br + 1]
    return {
        "stem_peak": float(np.nanmax(smv[stem])),
        "break_s": float(t[br]),
        "break_speed": float(smv[br]),
        "brake_peak": float(np.nanmin(brake_window)) if brake_window.size else np.nan,
        "speed_drop": float(smv[stem_i] - smv[br]),
        "reaccel": float(np.nanmax(a[after])) if after.stop - after.start > 1 else np.nan,
        "post_peak": float(np.nanmax(smv[after])) if after.stop - after.start else np.nan,
        "path_efficiency": (net / plen) if plen > 0.5 else np.nan,
        "burst_1s": float(np.nanmax(s[10:] - s[:-10])) if len(s) > 10 else np.nan,
        "clip_s": float(t[-1]) if len(t) else np.nan,
    }


def extract(tracking, drill, fn):
    rows = []
    sub = tracking[tracking.drill_name == drill]
    for event_id, g in sub.groupby("event_id", sort=False):
        feat = fn(g)
        feat["nfl_id"] = int(g.nfl_id.iloc[0])
        feat["event_id"] = event_id
        rows.append(feat)
    ev = pd.DataFrame(rows)
    return ev.groupby("nfl_id").mean(numeric_only=True).reset_index()


def spearman_pair(df, a, b, min_n=12):
    pair = df[[a, b]].apply(num).dropna()
    if len(pair) < min_n or pair[a].nunique() < 3:
        return {"n": int(len(pair)), "rho": None, "p": None}
    rho, p = spearmanr(pair[a], pair[b])
    return {"n": int(len(pair)), "rho": float(rho), "p": float(p)}


def residual_link(df, feat, outcome, controls):
    use = df[[feat, outcome] + controls].apply(num).dropna()
    if len(use) < 18:
        return {"n": int(len(use)), "rho": None, "p": None}
    def resid(y, X):
        fit = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
        return fit.resid
    rx = resid(use[feat], use[controls])
    ry = resid(use[outcome], use[controls])
    rho, p = spearmanr(rx, ry)
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def bh(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1.0)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type == "PLAYER"].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    merged_left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    base = merged_left.merge(
        outcomes.drop(columns=[c for c in outcomes.columns if c in merged_left.columns and c != "nfl_id"]),
        on="nfl_id",
        how="left",
    )
    base["draft_pick"] = num(base["draft_overall_pick"]).fillna(270)
    controls = ["forty", "combine_weight", "combine_height", "draft_pick"]

    db45 = extract(tracking, "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION", db_transition_features)
    db90 = extract(tracking, "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL", db_transition_features)
    curl = extract(tracking, "CURL_ROUTE_RIGHT", wr_break_features)
    comeback = extract(tracking, "COMEBACK_ROUTE_RIGHT", wr_break_features)
    slant = extract(tracking, "SLANT_ROUTE_LEFT", wr_break_features)

    tests = []
    db = base[base.combine_position == "DB"].merge(db45.add_prefix("t45_").rename(columns={"t45_nfl_id": "nfl_id"}), on="nfl_id", how="left")
    db = db.merge(db90.add_prefix("t90_").rename(columns={"t90_nfl_id": "nfl_id"}), on="nfl_id", how="left")
    db = db[db.coverage_snaps.fillna(0) >= 40]
    wr = base[base.combine_position == "WR"]
    wr = wr[wr.targets.fillna(0) >= 20]

    specs = []
    for feat in ["t45_pedal_peak", "t45_plant_speed", "t45_transition_burst", "t45_recover_2yds", "t90_transition_burst", "t90_plant_speed"]:
        specs.append(("DB", db, feat, "def_epa"))
        specs.append(("DB", db, feat, "tackle_rate"))
    wr_c = wr.merge(curl.add_prefix("curl_").rename(columns={"curl_nfl_id": "nfl_id"}), on="nfl_id", how="left")
    wr_b = wr.merge(comeback.add_prefix("cb_").rename(columns={"cb_nfl_id": "nfl_id"}), on="nfl_id", how="left")
    wr_s = wr.merge(slant.add_prefix("sl_").rename(columns={"sl_nfl_id": "nfl_id"}), on="nfl_id", how="left")
    for feat in ["curl_brake_peak", "curl_reaccel", "curl_break_speed", "curl_speed_drop"]:
        specs.append(("WR", wr_c, feat, "break_mean_sep"))
        specs.append(("WR", wr_c, feat, "mean_sep"))
    for feat in ["cb_brake_peak", "cb_reaccel", "cb_break_speed"]:
        specs.append(("WR", wr_b, feat, "break_mean_sep"))
    for feat in ["sl_path_efficiency", "sl_burst_1s", "sl_stem_peak"]:
        specs.append(("WR", wr_s, feat, "mean_sep"))

    rows = []
    for role, frame, feat, outcome in specs:
        if feat not in frame.columns or outcome not in frame.columns:
            continue
        raw = spearman_pair(frame, feat, outcome)
        inc = residual_link(frame, feat, outcome, controls)
        te = frame[frame.draft_year == 2025]
        hold = spearman_pair(te, feat, outcome, min_n=8)
        rows.append({"role": role, "feature": feat, "outcome": outcome, "raw": raw, "increment": inc, "holdout_2025": hold})

    p_inc = [r["increment"]["p"] if r["increment"]["p"] is not None else 1.0 for r in rows]
    q = bh(p_inc)
    for r, qi in zip(rows, q):
        r["q_inc"] = float(qi)

    report = {
        "n_tests": len(rows),
        "n_db": int(len(db)),
        "n_wr": int(len(wr)),
        "tests": rows,
        "survivors_q10": [r for r in rows if r["q_inc"] < 0.10],
    }
    with open(OUT / "prespecified_skill_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("n_tests", len(rows), "db", len(db), "wr", len(wr))
    ranked = sorted(rows, key=lambda r: (r["increment"]["p"] is None, r["increment"]["p"] if r["increment"]["p"] is not None else 9))
    for r in ranked[:15]:
        print(r["role"], r["feature"], r["outcome"], "inc", r["increment"], "hold", r["holdout_2025"], "q", round(r["q_inc"], 3))
    print("survivors", len(report["survivors_q10"]))


if __name__ == "__main__":
    main()
