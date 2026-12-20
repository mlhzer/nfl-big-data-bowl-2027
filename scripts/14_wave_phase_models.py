"""Phase-aware wave-drill models: plant burst, Sunday pass-set, increment, holdout."""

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
OUT.mkdir(parents=True, exist_ok=True)

OL_POS = {"T", "G", "C", "EXTRA_OL"}
FIVE = "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"
FRONT = "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION"


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"])


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def spearman_pair(df: pd.DataFrame, a: str, b: str, min_n: int = 12) -> dict:
    pair = df[[a, b]].apply(num).dropna()
    if len(pair) < min_n or pair[a].nunique() < 3 or pair[b].nunique() < 3:
        return {"n": int(len(pair)), "rho": None, "p": None}
    rho, p = spearmanr(pair[a], pair[b])
    return {"n": int(len(pair)), "rho": float(rho), "p": float(p)}


def residualize(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    df = pd.concat([y, X], axis=1).dropna()
    out = pd.Series(np.nan, index=y.index)
    if len(df) < 12:
        return out
    fit = sm.OLS(df.iloc[:, 0], sm.add_constant(df.iloc[:, 1:], has_constant="add")).fit()
    out.loc[df.index] = fit.resid
    return out


def ols_pack(df: pd.DataFrame, y: str, cols: list[str], weights: str | None = None) -> dict | None:
    use_cols = [y] + cols + ([weights] if weights else [])
    use = df[use_cols].apply(num).dropna()
    if len(use) < max(15, len(cols) + 8):
        return None
    X = sm.add_constant(use[cols], has_constant="add")
    if weights:
        fit = sm.WLS(use[y], X, weights=use[weights]).fit()
    else:
        fit = sm.OLS(use[y], X).fit()
    return {
        "n": int(fit.nobs),
        "r2": float(fit.rsquared),
        "adj_r2": float(fit.rsquared_adj),
        "params": {k: float(v) for k, v in fit.params.items()},
        "pvalues": {k: float(v) for k, v in fit.pvalues.items()},
        "weighted": bool(weights),
    }


def holdout_pack(df: pd.DataFrame, y: str, base: list[str], extra: list[str]) -> dict:
    use = df[["draft_year", y] + base + extra].apply(num).dropna()
    tr = use[use["draft_year"].isin([2023, 2024])]
    te = use[use["draft_year"] == 2025]
    out = {"n_train": int(len(tr)), "n_test": int(len(te))}
    feat_te = spearman_pair(te, extra[0], y, min_n=8) if extra else {"n": 0, "rho": None, "p": None}
    out["test_feature"] = feat_te
    if len(tr) < 12 or len(te) < 6:
        return out
    for name, cols in [("base", base), ("plus", base + extra)]:
        fit = sm.OLS(tr[y], sm.add_constant(tr[cols], has_constant="add")).fit()
        pred = fit.predict(sm.add_constant(te[cols], has_constant="add"))
        rho, p = spearmanr(pred, te[y])
        out[name] = {"train_r2": float(fit.rsquared), "test_rho": float(rho), "test_p": float(p)}
    return out


def year_links(df: pd.DataFrame, feat: str, y: str) -> dict:
    out = {}
    for year, g in df.groupby("draft_year"):
        out[str(int(year))] = spearman_pair(g, feat, y, min_n=8)
    return out


def smooth_speed(s: np.ndarray) -> np.ndarray:
    return pd.Series(s, dtype=float).rolling(3, center=True, min_periods=1).mean().to_numpy()


def five_yard_features(tr: pd.DataFrame) -> dict:
    d = tr.sort_values("time")
    s = d["s"].to_numpy(dtype=float)
    x = d["x"].to_numpy(dtype=float)
    y = d["y"].to_numpy(dtype=float)
    direc = d["dir"].to_numpy(dtype=float)
    t = np.arange(len(s), dtype=float) * 0.1
    sm = smooth_speed(s)
    finish_hits = np.where((sm >= 4.5) & (t >= 4.0))[0]
    finish_i = int(finish_hits[0]) if finish_hits.size else max(len(s) - 25, int(0.7 * len(s)))
    slide = slice(0, max(finish_i, 8))
    s_slide = sm[slide]
    t_slide = t[slide]

    gain = s[10:] - s[:-10] if len(s) > 10 else np.array([np.nan])
    burst_i = int(np.nanargmax(gain)) if np.isfinite(gain).any() else 0
    burst_1s = float(gain[burst_i]) if gain.size else np.nan

    plants = []
    for i in range(3, max(finish_i - 3, 4)):
        if i >= len(sm) - 2:
            break
        if sm[i] <= sm[i - 1] and sm[i] <= sm[i + 1] and sm[i] < 1.25:
            if plants and (t[i] - t[plants[-1]]) < 0.6:
                if sm[i] < sm[plants[-1]]:
                    plants[-1] = i
                continue
            plants.append(i)

    plant_bursts = []
    plant_recover = []
    for i in plants:
        j = min(i + 10, len(s) - 1)
        plant_bursts.append(float(sm[j] - sm[i]))
        hit = np.where(sm[i:] >= 3.0)[0]
        plant_recover.append(float(hit[0] * 0.1) if hit.size else np.nan)

    first_move = np.where(sm >= 1.5)[0]
    heading = np.abs((np.diff(direc) + 180.0) % 360.0 - 180.0)
    fast = sm[1:] >= 1.2
    reversals = int(np.nansum((heading >= 80.0) & fast))

    step = np.clip(np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])), 0, 2)
    step[0] = 0.0
    dist = np.cumsum(step)

    return {
        "duration_s": float(t[-1]),
        "finish_onset_s": float(t[finish_i]),
        "burst_1s": burst_1s,
        "burst_start_s": float(t[burst_i]),
        "burst_speed_at_start": float(s[burst_i]),
        "slide_peak": float(np.nanmax(s_slide)) if len(s_slide) else np.nan,
        "slide_mean": float(np.nanmean(s_slide)) if len(s_slide) else np.nan,
        "first_move_s": float(t[first_move[0]]) if first_move.size else np.nan,
        "n_plants": int(len(plants)),
        "plant_burst_max": float(np.nanmax(plant_bursts)) if plant_bursts else np.nan,
        "plant_burst_mean": float(np.nanmean(plant_bursts)) if plant_bursts else np.nan,
        "plant_recover_min": float(np.nanmin(plant_recover)) if plant_recover else np.nan,
        "reversals": reversals,
        "slide_path_yd": float(dist[min(finish_i, len(dist) - 1)]),
        "finish_peak": float(np.nanmax(s[finish_i:])) if finish_i < len(s) else float(np.nanmax(s)),
        "early_peak_4s": float(np.nanmax(s[t <= 4.0])) if np.any(t <= 4.0) else np.nan,
    }


def front_wave_features(tr: pd.DataFrame) -> dict:
    d = tr.sort_values("time")
    s = d["s"].to_numpy(dtype=float)
    t = np.arange(len(s), dtype=float) * 0.1
    sm = smooth_speed(s)
    hit5 = np.where(sm >= 5.0)[0]
    finish_hits = np.where((sm >= 6.0) & (t >= 4.0))[0]
    finish_i = int(finish_hits[0]) if finish_hits.size else max(len(s) - 20, int(0.65 * len(s)))
    early = t <= 4.0
    gain = s[10:] - s[:-10] if len(s) > 10 else np.array([np.nan])
    return {
        "duration_s": float(t[-1]),
        "time_to_5": float(t[hit5[0]]) if hit5.size else np.nan,
        "early_peak_4s": float(np.nanmax(s[early])) if early.any() else np.nan,
        "early_mean_4s": float(np.nanmean(s[early])) if early.any() else np.nan,
        "burst_1s": float(np.nanmax(gain)) if gain.size else np.nan,
        "finish_onset_s": float(t[min(finish_i, len(t) - 1)]),
        "finish_peak": float(np.nanmax(s[finish_i:])) if finish_i < len(s) else float(np.nanmax(s)),
        "peak_speed": float(np.nanmax(s)),
        "first_2s_disp": float(
            np.nansum(
                np.clip(
                    np.hypot(
                        np.diff(d["x"].to_numpy(dtype=float)[:21], prepend=d["x"].iloc[0]),
                        np.diff(d["y"].to_numpy(dtype=float)[:21], prepend=d["y"].iloc[0]),
                    ),
                    0,
                    2,
                )
            )
        ),
    }


def extract_drill(tracking: pd.DataFrame, drill: str, fn) -> pd.DataFrame:
    rows = []
    sub = tracking[tracking["drill_name"] == drill]
    for event_id, g in sub.groupby("event_id", sort=False):
        feat = fn(g)
        meta = g.iloc[0]
        feat.update({"event_id": event_id, "nfl_id": int(meta["nfl_id"]), "draft_year": int(meta["draft_year"])})
        rows.append(feat)
    return pd.DataFrame(rows)


def sunday_pass_set() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id", how="left")
    reg = plays[plays["season_type"] == "REG"].copy()
    pb = reg[reg["pressure_allowed"].notna() & reg["lined_up_position"].astype(str).isin(OL_POS)].copy()
    pb["pressure"] = as_bool(pb["pressure_allowed"]).astype(float)
    pb["sack_allowed"] = num(pb["sack_allowed"])
    merged = kin.merge(
        pb[["game_id", "play_id", "nfl_id", "pressure", "sack_allowed", "lined_up_position", "season"]],
        on=["game_id", "play_id", "nfl_id"],
        how="inner",
    )
    player = merged.groupby("nfl_id").agg(
        pass_set_plays=("play_id", "size"),
        sunday_pass_disp_1s=("disp_1s", "mean"),
        sunday_pass_peak_1s=("peak_speed_1s", "mean"),
        sunday_pass_burst_1s=("burst_1s", "mean"),
        sunday_pass_pressure=("pressure", "mean"),
        sunday_pass_sack=("sack_allowed", "mean"),
    )
    return player.reset_index()


def prepare_base() -> pd.DataFrame:
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    base = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    keep = [
        "nfl_id",
        "pass_block_snaps",
        "pressure_rate",
        "sack_rate",
        "mean_peak_pressure_prob",
        "mean_time_to_pressure_allowed",
        "rush_snaps",
        "mean_get_off",
        "pressure_rate_def",
        "quick_pressure_rate",
        "reg_snaps",
    ]
    base = base.merge(outcomes[keep], on="nfl_id", how="left")
    base["draft_pick"] = num(base["draft_overall_pick"]).fillna(270)
    for c in [
        "forty",
        "ten_yd_split",
        "combine_weight",
        "combine_height",
        "arm_length",
        "ngs_athleticism_score",
        "pass_block_snaps",
        "pressure_rate",
        "sack_rate",
        "mean_peak_pressure_prob",
        "rush_snaps",
        "pressure_rate_def",
        "mean_get_off",
    ]:
        if c in base.columns:
            base[c] = num(base[c])
    return base


def screen_features(df: pd.DataFrame, feats: list[str], outcomes: list[str]) -> list[dict]:
    rows = []
    for feat in feats:
        for y in outcomes:
            rec = spearman_pair(df, feat, y)
            rec.update({"feature": feat, "outcome": y})
            rows.append(rec)
    return rows


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking["entity_type"] == "PLAYER"].copy()
    five = extract_drill(tracking, FIVE, five_yard_features)
    front = extract_drill(tracking, FRONT, front_wave_features)
    base = prepare_base()
    sunday = sunday_pass_set()

    ol = base.merge(five.drop(columns=["draft_year"]), on="nfl_id", how="inner").merge(sunday, on="nfl_id", how="left")
    ol80 = ol[ol["pass_block_snaps"].fillna(0) >= 80].copy()
    ol40 = ol[ol["pass_block_snaps"].fillna(0) >= 40].copy()
    tackles = ol[(ol["nfl_position"] == "T") & (ol["pass_block_snaps"].fillna(0) >= 40)].copy()
    tackles80 = ol[(ol["nfl_position"] == "T") & (ol["pass_block_snaps"].fillna(0) >= 80)].copy()

    five_feats = [
        "burst_1s",
        "plant_burst_max",
        "plant_burst_mean",
        "plant_recover_min",
        "slide_peak",
        "slide_mean",
        "first_move_s",
        "early_peak_4s",
        "finish_peak",
        "n_plants",
        "reversals",
        "slide_path_yd",
    ]
    ol_outcomes = ["sack_rate", "pressure_rate", "mean_peak_pressure_prob"]

    report: dict = {
        "five_audit": {
            "n": int(len(five)),
            "median_burst_speed_at_start": float(five["burst_speed_at_start"].median()),
            "median_burst_start_s": float(five["burst_start_s"].median()),
            "median_finish_onset_s": float(five["finish_onset_s"].median()),
            "burst_before_finish_rate": float((five["burst_start_s"] < five["finish_onset_s"] - 0.5).mean()),
            "note": "Five-yard wave burst_1s is typically a plant-and-go from near-stop during slide/shuffle, before the late finish sprint.",
        },
        "samples": {
            "ol80": int(len(ol80)),
            "ol40": int(len(ol40)),
            "tackles40": int(len(tackles)),
            "tackles80": int(len(tackles80)),
        },
        "ol80_screen": screen_features(ol80, five_feats + ["forty", "sunday_pass_disp_1s"], ol_outcomes),
        "tackle40_screen": screen_features(tackles, five_feats + ["forty", "sunday_pass_disp_1s"], ol_outcomes),
        "sunday_validation": {
            "ol80_disp_vs_pressure": spearman_pair(ol80, "sunday_pass_disp_1s", "pressure_rate"),
            "ol80_disp_vs_sack": spearman_pair(ol80, "sunday_pass_disp_1s", "sack_rate"),
            "tackle40_disp_vs_sack": spearman_pair(tackles, "sunday_pass_disp_1s", "sack_rate"),
            "ol80_burst_vs_sunday_disp": spearman_pair(ol80, "burst_1s", "sunday_pass_disp_1s"),
            "ol80_plant_vs_sunday_disp": spearman_pair(ol80, "plant_burst_max", "sunday_pass_disp_1s"),
            "tackle40_burst_vs_sunday_disp": spearman_pair(tackles, "burst_1s", "sunday_pass_disp_1s"),
        },
        "independence": {
            "ol80_burst_vs_forty": spearman_pair(ol80, "burst_1s", "forty"),
            "ol80_plant_vs_forty": spearman_pair(ol80, "plant_burst_max", "forty"),
            "ol80_finish_vs_forty": spearman_pair(ol80, "finish_peak", "forty"),
            "tackle40_burst_vs_forty": spearman_pair(tackles, "burst_1s", "forty"),
        },
        "year_links": {
            "ol40_burst_sack": year_links(ol40, "burst_1s", "sack_rate"),
            "ol40_burst_pressure": year_links(ol40, "burst_1s", "pressure_rate"),
            "tackle40_burst_sack": year_links(tackles, "burst_1s", "sack_rate"),
            "ol40_plant_sack": year_links(ol40, "plant_burst_max", "sack_rate"),
        },
    }

    controls = ["combine_weight", "draft_pick", "arm_length", "ngs_athleticism_score"]
    report["models"] = {}
    for label, frame in [("ol80", ol80), ("tackle40", tackles), ("tackle80", tackles80)]:
        report["models"][label] = {}
        for y in ["sack_rate", "pressure_rate"]:
            base_fit = ols_pack(frame, y, controls)
            plus_burst = ols_pack(frame, y, controls + ["burst_1s"])
            plus_plant = ols_pack(frame, y, controls + ["plant_burst_max"])
            w_burst = ols_pack(frame, y, controls + ["burst_1s"], weights="pass_block_snaps")
            report["models"][label][y] = {
                "base": base_fit,
                "plus_burst": plus_burst,
                "plus_plant": plus_plant,
                "wls_burst": w_burst,
                "holdout_burst": holdout_pack(frame, y, controls, ["burst_1s"]),
                "holdout_plant": holdout_pack(frame, y, controls, ["plant_burst_max"]),
            }

    # Residual increment: burst after forty + size + draft.
    report["residual"] = {}
    for label, frame in [("ol80", ol80), ("tackle40", tackles)]:
        report["residual"][label] = {}
        for feat in ["burst_1s", "plant_burst_max"]:
            for y in ["sack_rate", "pressure_rate"]:
                use = frame[[feat, y, "forty", "combine_weight", "draft_pick"]].apply(num).dropna()
                if len(use) < 15:
                    report["residual"][label][f"{feat}__{y}"] = {"n": int(len(use))}
                    continue
                rx = residualize(use[feat], use[["forty", "combine_weight", "draft_pick"]])
                ry = residualize(use[y], use[["forty", "combine_weight", "draft_pick"]])
                pair = pd.concat([rx, ry], axis=1).dropna()
                rho, p = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1]) if len(pair) >= 12 else (np.nan, np.nan)
                report["residual"][label][f"{feat}__{y}"] = {"n": int(len(pair)), "rho": float(rho), "p": float(p)}

    # Interior wave
    interior = base.merge(front.drop(columns=["draft_year"]), on="nfl_id", how="inner")
    interior = interior[interior["nfl_position"].isin(["DT", "NT"])].copy()
    inn40 = interior[interior["rush_snaps"].fillna(0) >= 40].copy()
    front_feats = ["time_to_5", "early_peak_4s", "early_mean_4s", "burst_1s", "finish_peak", "first_2s_disp", "forty"]
    report["interior"] = {
        "n40": int(len(inn40)),
        "screen": screen_features(inn40, front_feats, ["pressure_rate_def", "mean_get_off", "quick_pressure_rate"]),
        "time_to_5_vs_forty": spearman_pair(inn40, "time_to_5", "forty"),
        "early_peak_vs_forty": spearman_pair(inn40, "early_peak_4s", "forty"),
        "year_time_to_5_pressure": year_links(inn40, "time_to_5", "pressure_rate_def"),
        "models": {},
    }
    inn_controls = ["forty", "combine_weight", "draft_pick"]
    for feat in ["time_to_5", "early_peak_4s"]:
        report["interior"]["models"][feat] = {
            "pressure_base": ols_pack(inn40, "pressure_rate_def", inn_controls),
            "pressure_plus": ols_pack(inn40, "pressure_rate_def", inn_controls + [feat]),
            "holdout": holdout_pack(inn40, "pressure_rate_def", inn_controls, [feat]),
        }
        use = inn40[[feat, "pressure_rate_def"] + inn_controls].apply(num).dropna()
        if len(use) >= 15:
            rx = residualize(use[feat], use[inn_controls])
            ry = residualize(use["pressure_rate_def"], use[inn_controls])
            pair = pd.concat([rx, ry], axis=1).dropna()
            rho, p = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            report["interior"]["models"][feat]["residual"] = {"n": int(len(pair)), "rho": float(rho), "p": float(p)}

    # Named tackle board for football sense checks.
    board_cols = [
        "nfl_id",
        "display_name",
        "draft_year",
        "nfl_position",
        "pass_block_snaps",
        "burst_1s",
        "plant_burst_max",
        "forty",
        "sack_rate",
        "pressure_rate",
        "sunday_pass_disp_1s",
        "draft_pick",
    ]
    board = tackles[board_cols].sort_values("burst_1s", ascending=False)
    board.to_csv(OUT / "tackle_wave_players.csv", index=False)
    ol[board_cols + ["plant_burst_mean", "slide_peak", "finish_peak"]].to_csv(OUT / "ol_wave_players.csv", index=False)

    five.to_csv(OUT / "five_yard_wave_events.csv", index=False)
    front.to_csv(OUT / "front_wave_events.csv", index=False)
    with open(OUT / "wave_phase_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("FIVE audit", json.dumps(report["five_audit"], indent=2))
    print("samples", report["samples"])
    print("sunday", json.dumps(report["sunday_validation"], indent=2))
    print("independence", json.dumps(report["independence"], indent=2))
    print("year", json.dumps(report["year_links"], indent=2))
    print("ol80 burst sack", [r for r in report["ol80_screen"] if r["feature"] == "burst_1s"])
    print("tackle40 burst sack", [r for r in report["tackle40_screen"] if r["feature"] == "burst_1s"])
    print("models ol80 sack plus_burst", json.dumps(report["models"]["ol80"]["sack_rate"]["plus_burst"], indent=2))
    print("holdout ol80 sack burst", json.dumps(report["models"]["ol80"]["sack_rate"]["holdout_burst"], indent=2))
    print("holdout tackle40 sack burst", json.dumps(report["models"]["tackle40"]["sack_rate"]["holdout_burst"], indent=2))
    print("residual", json.dumps(report["residual"], indent=2))
    print("interior n", report["interior"]["n40"])
    print("interior models", json.dumps(report["interior"]["models"], indent=2))
    print("wrote", OUT / "wave_phase_report.json")


if __name__ == "__main__":
    main()
