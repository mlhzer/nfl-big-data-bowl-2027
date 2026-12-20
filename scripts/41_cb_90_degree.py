"""CB 90-degree break time-to-5 vs coverage EPA, with year and season holdouts."""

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
DRILL = "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"
DB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == DRILL)]
    rows = []
    for event_id, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        onset = 0
        hit = np.where(s >= 1.0)[0]
        if hit.size:
            onset = int(hit[0])
        t5 = np.where(s[onset:] >= 5.0)[0]
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "draft_year": int(d.draft_year.iloc[0]),
                "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
                "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
                "peak_speed": float(np.nanmax(s)),
                "duration_s": (len(s) - 1) * 0.1,
            }
        )
    events = pd.DataFrame(rows)
    player = events.groupby("nfl_id")[["time_to_5", "peak_speed", "duration_s"]].mean().reset_index()

    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    board = cb.merge(player, on="nfl_id", how="left")
    board = board.merge(players[["nfl_id", "draft_overall_pick"]], on="nfl_id", how="left")
    board = board.merge(combine[["nfl_id", "combine_weight", "combine_height"]], on="nfl_id", how="left")
    board["draft_pick"] = num(board["draft_overall_pick"]).fillna(270)

    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    cov = reg[
        reg.lined_up_position.astype(str).isin(DB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ].copy()
    cov["epa"] = num(cov.expected_points_added)
    seasons = cov.groupby(["nfl_id", "season"]).agg(snaps=("play_id", "size"), coverage_epa=("epa", "mean")).reset_index()

    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    sunday = kin.merge(cov[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
    sunday = sunday.groupby("nfl_id").disp_1s.mean().rename("sunday_disp").reset_index()
    board = board.merge(sunday, on="nfl_id", how="left")

    report = {
        "n_events": int(len(events)),
        "attempts_per_player": {str(int(k)): int(v) for k, v in events.groupby("nfl_id").size().value_counts().to_dict().items()},
        "median_time_to_5": float(events.time_to_5.median()),
        "n_cb": int(board.time_to_5.notna().sum()),
        "career": {
            "t5_epa": pair(board, "time_to_5", "coverage_epa"),
            "t5_forty": pair(board, "time_to_5", "forty"),
            "t5_pedal": pair(board, "time_to_5", "time_to_5yds"),
            "peak_epa": pair(board, "peak_speed", "coverage_epa"),
            "t5_sunday": pair(board, "time_to_5", "sunday_disp"),
        },
        "years": {},
        "season_links": {},
        "iqr_by_year": {},
    }
    for year, g in board.groupby("draft_year"):
        report["years"][str(int(year))] = {
            "t5_epa": pair(g, "time_to_5", "coverage_epa", min_n=6),
            "t5_sunday": pair(g, "time_to_5", "sunday_disp", min_n=6),
        }
        report["iqr_by_year"][str(int(year))] = float(g.time_to_5.quantile(0.75) - g.time_to_5.quantile(0.25))

    merged = seasons.merge(board[["nfl_id", "draft_year", "time_to_5"]], on="nfl_id")
    for (draft, seas), g in merged.groupby(["draft_year", "season"]):
        use = g[g.snaps >= 40]
        report["season_links"][f"{int(draft)}_{int(seas)}"] = pair(use, "time_to_5", "coverage_epa", min_n=6)

    report["career"]["t5_comp"] = pair(board, "time_to_5", "completion_allowed")
    y2023 = board[board.draft_year == 2023]
    loo = []
    for i, row in y2023.iterrows():
        rec = pair(y2023.drop(i), "time_to_5", "coverage_epa", min_n=6)
        rec["dropped"] = row["display_name"]
        loo.append(rec)
    rhos = [r["rho"] for r in loo if r["rho"] is not None]
    report["loo_2023"] = {"rho_min": float(min(rhos)), "rho_max": float(max(rhos)), "all_negative": all(r < 0 for r in rhos)}

    use = board.dropna(subset=["time_to_5", "coverage_epa", "forty", "combine_weight", "combine_height", "draft_pick"])
    report["increment"] = {"n": int(len(use))}
    if len(use) >= 15:
        controls = ["forty", "combine_weight", "combine_height", "draft_pick"]

        def resid(col):
            return sm.OLS(use[col], sm.add_constant(use[controls], has_constant="add")).fit().resid

        rho, p = spearmanr(resid("time_to_5"), resid("coverage_epa"))
        report["increment"]["residual"] = {"n": int(len(use)), "rho": float(rho), "p": float(p)}
        base = sm.OLS(use["coverage_epa"], sm.add_constant(use[controls], has_constant="add")).fit()
        plus = sm.OLS(use["coverage_epa"], sm.add_constant(use[controls + ["time_to_5"]], has_constant="add")).fit()
        report["increment"]["r2_base"] = float(base.rsquared)
        report["increment"]["r2_plus"] = float(plus.rsquared)
        report["increment"]["t5_p"] = float(plus.pvalues["time_to_5"])

    with open(OUT / "cb_90_degree_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
