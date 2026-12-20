"""DL first-step translation: Combine pass-rush drills to Sunday get-off and pressure."""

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
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def spearman(df, a, b):
    pair = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 12:
        return np.nan, np.nan, int(len(pair))
    rho, p = spearmanr(pair[a], pair[b])
    return float(rho), float(p), int(len(pair))


def ols_table(df, y, cols):
    use = df[[y] + cols].apply(pd.to_numeric, errors="coerce").dropna()
    fit = sm.OLS(use[y], sm.add_constant(use[cols], has_constant="add")).fit()
    return {
        "n": int(fit.nobs),
        "r2": float(fit.rsquared),
        "adj_r2": float(fit.rsquared_adj),
        "params": {k: float(v) for k, v in fit.params.items()},
        "pvalues": {k: float(v) for k, v in fit.pvalues.items()},
    }


def main() -> None:
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    players = pd.read_parquet(OUT / "combine_player_features.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    game_plays = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    pbp = pd.read_parquet(ROOT / "data" / "processed" / "player_play.parquet")
    games = pd.read_parquet(ROOT / "data" / "processed" / "games.parquet")

    rush_drills = events[events["drill_name"].isin(["PASS_RUSH_DRILL", "RUN_THE_HOOP_DRILL", "RUN_AND_CLUB_DRILL"])].copy()
    # Attempt reliability for pass rush peak accel.
    pr = events[events["drill_name"] == "PASS_RUSH_DRILL"]
    rel_rows = []
    for nfl_id, g in pr.groupby("nfl_id"):
        if g["attempt"].nunique() >= 2 and g["peak_accel"].notna().sum() >= 2:
            a1 = g.sort_values("attempt").iloc[0]["peak_accel"]
            a2 = g.sort_values("attempt").iloc[1]["peak_accel"]
            rel_rows.append({"nfl_id": nfl_id, "a1": a1, "a2": a2})
    rel = pd.DataFrame(rel_rows)
    rel_rho, rel_p, rel_n = spearman(rel, "a1", "a2") if len(rel) else (np.nan, np.nan, 0)

    comb = (
        rush_drills.groupby(["nfl_id", "drill_name"])
        .agg(
            peak_accel=("peak_accel", "max"),
            burst_1s=("burst_1s", "max"),
            peak_speed=("peak_speed", "max"),
            time_to_5yds=("time_to_5yds", "min"),
            time_to_8yds=("time_to_8yds", "min"),
        )
        .reset_index()
    )
    wide = comb.pivot(index="nfl_id", columns="drill_name")
    wide.columns = [f"{d}__{f}" for f, d in wide.columns]
    wide = wide.reset_index()

    # Sunday rush snaps only.
    pbp = pbp.merge(games[["game_id", "season", "season_type"]], on="game_id", how="left")
    rush_keys = pbp[
        (pbp["season_type"] == "REG")
        & pbp["player_get_off"].notna()
        & pbp["lined_up_position"].astype(str).isin(["EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"])
    ][["game_id", "play_id", "nfl_id", "player_get_off", "time_to_pressure", "quick_pressure", "sack", "season"]].copy()
    for c in ["player_get_off", "time_to_pressure", "quick_pressure", "sack"]:
        rush_keys[c] = pd.to_numeric(rush_keys[c], errors="coerce")
    rush_game = game_plays.merge(rush_keys, on=["game_id", "play_id", "nfl_id"], how="inner")
    sunday = rush_game.groupby("nfl_id").agg(
        rush_track_snaps=("play_id", "size"),
        sunday_burst_1s=("burst_1s", "mean"),
        sunday_disp_1s=("disp_1s", "mean"),
        sunday_time_to_4=("time_to_4yds", "median"),
        sunday_peak_speed=("peak_speed", "mean"),
        sunday_get_off=("player_get_off", "mean"),
        sunday_quick_pressure=("quick_pressure", "mean"),
        sunday_pressure=("time_to_pressure", lambda s: float(s.notna().mean())),
    ).reset_index()

    df = players[players["combine_position"] == "DL"].merge(wide, on="nfl_id", how="left")
    df = df.merge(sunday, on="nfl_id", how="left")
    df = df.merge(
        outcomes[["nfl_id", "rush_snaps", "mean_get_off", "pressure_rate_def", "quick_pressure_rate", "sack_rate_def"]],
        on="nfl_id",
        how="left",
    )
    df["draft_overall_pick"] = pd.to_numeric(df["draft_overall_pick"], errors="coerce").fillna(270)
    df.to_csv(OUT / "dl_first_step_players.csv", index=False)

    report = {
        "pass_rush_peak_accel_attempt_reliability": {"rho": rel_rho, "p": rel_p, "n": rel_n},
        "links": {},
        "models": {},
    }
    checks = [
        ("PASS_RUSH_DRILL__peak_accel", "sunday_burst_1s"),
        ("PASS_RUSH_DRILL__peak_accel", "quick_pressure_rate"),
        ("PASS_RUSH_DRILL__peak_accel", "pressure_rate_def"),
        ("RUN_THE_HOOP_DRILL__time_to_5yds", "mean_get_off"),
        ("RUN_THE_HOOP_DRILL__time_to_5yds", "sunday_time_to_4"),
        ("sunday_time_to_4", "mean_get_off"),
        ("sunday_burst_1s", "pressure_rate_def"),
        ("sunday_disp_1s", "quick_pressure_rate"),
        ("forty", "pressure_rate_def"),
        ("forty", "quick_pressure_rate"),
        ("FORTY_YARD_DASH__forty_peak_speed__best", "pressure_rate_def"),
    ]
    sub = df[df["rush_snaps"].fillna(0) >= 40]
    for a, b in checks:
        if a in sub.columns and b in sub.columns:
            rho, p, n = spearman(sub, a, b)
            report["links"][f"{a}__{b}"] = {"rho": rho, "p": p, "n": n}

    model_df = sub.dropna(subset=["quick_pressure_rate", "PASS_RUSH_DRILL__peak_accel"])
    base_cols = ["forty", "combine_weight", "draft_overall_pick", "ngs_athleticism_score"]
    try:
        report["models"]["quick_pressure_baseline"] = ols_table(model_df, "quick_pressure_rate", base_cols)
        report["models"]["quick_pressure_plus_pass_rush_accel"] = ols_table(
            model_df, "quick_pressure_rate", base_cols + ["PASS_RUSH_DRILL__peak_accel"]
        )
    except Exception as exc:
        report["models"]["error"] = str(exc)

    # Holdout: fit 2023-24, score 2025 rank correlation.
    train = model_df[model_df["draft_year"].isin([2023, 2024])]
    test = model_df[model_df["draft_year"] == 2025]
    holdout = {"n_train": int(len(train)), "n_test": int(len(test))}
    if len(train) >= 20 and len(test) >= 8:
        cols = base_cols + ["PASS_RUSH_DRILL__peak_accel"]
        tr = train[["quick_pressure_rate"] + cols].apply(pd.to_numeric, errors="coerce").dropna()
        te = test[["quick_pressure_rate"] + cols].apply(pd.to_numeric, errors="coerce").dropna()
        fit = sm.OLS(tr["quick_pressure_rate"], sm.add_constant(tr[cols], has_constant="add")).fit()
        pred = fit.predict(sm.add_constant(te[cols], has_constant="add"))
        rho, p = spearmanr(pred, te["quick_pressure_rate"])
        holdout.update({"spearman_pred_vs_actual": float(rho), "p": float(p), "n_test_complete": int(len(te)), "train_r2": float(fit.rsquared)})
        # baseline holdout
        fit0 = sm.OLS(tr["quick_pressure_rate"], sm.add_constant(tr[base_cols], has_constant="add")).fit()
        pred0 = fit0.predict(sm.add_constant(te[base_cols], has_constant="add"))
        rho0, p0 = spearmanr(pred0, te["quick_pressure_rate"])
        holdout.update({"baseline_spearman": float(rho0), "baseline_p": float(p0), "baseline_train_r2": float(fit0.rsquared)})
    report["holdout_2025"] = holdout

    # Board: residual quick pressure vs expected from forty/size/draft.
    board_src = sub.dropna(subset=["quick_pressure_rate", "forty", "combine_weight", "draft_overall_pick"]).copy()
    if len(board_src) >= 20:
        fit = sm.OLS(
            board_src["quick_pressure_rate"],
            sm.add_constant(board_src[["forty", "combine_weight", "draft_overall_pick"]], has_constant="add"),
        ).fit()
        board_src["expected_qp"] = fit.predict(sm.add_constant(board_src[["forty", "combine_weight", "draft_overall_pick"]], has_constant="add"))
        board_src["qp_residual"] = board_src["quick_pressure_rate"] - board_src["expected_qp"]
        board = board_src.sort_values("qp_residual", ascending=False)[
            ["display_name", "draft_year", "nfl_position", "forty", "draft_overall_pick", "PASS_RUSH_DRILL__peak_accel", "quick_pressure_rate", "qp_residual", "pressure_rate_def", "mean_get_off"]
        ]
        board.to_csv(OUT / "dl_hidden_pressure_board.csv", index=False)
        report["board_top5"] = board.head(5).to_dict(orient="records")
        report["board_bottom5"] = board.tail(5).to_dict(orient="records")

    (OUT / "dl_first_step_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
