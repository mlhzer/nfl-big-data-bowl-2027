"""Pool LINE and LINE_DRILL clocks for corners vs coverage EPA."""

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
DRILLS = {"LINE", "LINE_DRILL"}
DB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def season_epa() -> pd.DataFrame:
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
    return cov.groupby(["nfl_id", "season"]).agg(snaps=("play_id", "size"), coverage_epa=("epa", "mean")).reset_index()


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name.isin(DRILLS))]
    rows = []
    for event_id, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        x = d.x.to_numpy(float)
        y = d.y.to_numpy(float)
        onset = 0
        hit = np.where(s >= 1.0)[0]
        if hit.size:
            onset = int(hit[0])
        end = min(onset + 10, len(s) - 1)
        t5 = np.where(s[onset:] >= 5.0)[0]
        rows.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "draft_year": int(d.draft_year.iloc[0]),
                "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
                "drill_name": str(d.drill_name.iloc[0]),
                "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])),
                "time_to_5": float(t5[0] * 0.1) if t5.size else np.nan,
                "peak_speed": float(np.nanmax(s)),
            }
        )
    events = pd.DataFrame(rows)
    player = events.groupby("nfl_id")[["disp_1s", "time_to_5", "peak_speed", "draft_year"]].mean().reset_index()

    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    board = cb.merge(player, on="nfl_id", how="inner", suffixes=("", "_line"))
    seasons = season_epa()

    rel_pairs = {"time_to_5": [], "disp_1s": []}
    for _, g in events.groupby("nfl_id"):
        g = g.sort_values("attempt")
        if len(g) >= 2:
            rel_pairs["disp_1s"].append({"a": float(g.disp_1s.iloc[0]), "b": float(g.disp_1s.iloc[1])})
            if g.time_to_5.notna().sum() >= 2:
                vals = g.time_to_5.dropna().to_numpy()
                rel_pairs["time_to_5"].append({"a": float(vals[0]), "b": float(vals[1])})

    report = {
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "drills_by_year": events.groupby(["draft_year", "drill_name"]).size().astype(int).to_dict(),
        "median_time_to_5_by_year": {str(int(y)): float(g.time_to_5.median()) for y, g in events.groupby("draft_year")},
        "n_cb": int(len(board)),
        "career": {
            "t5_epa": pair(board, "time_to_5", "coverage_epa"),
            "disp_epa": pair(board, "disp_1s", "coverage_epa"),
            "peak_epa": pair(board, "peak_speed", "coverage_epa"),
            "t5_vs_pedal_t5": pair(board, "time_to_5", "time_to_5yds"),
            "t5_forty": pair(board, "time_to_5", "forty"),
            "iqr_time_to_5_by_year": {
                str(int(y)): float(g.time_to_5.quantile(0.75) - g.time_to_5.quantile(0.25))
                for y, g in board.groupby("draft_year")
            },
        },
        "years": {
            str(int(y)): {
                "t5_epa": pair(g, "time_to_5", "coverage_epa", min_n=6),
                "disp_epa": pair(g, "disp_1s", "coverage_epa", min_n=6),
            }
            for y, g in board.groupby("draft_year")
        },
        "attempt_reliability": {k: pair(pd.DataFrame(v), "a", "b") for k, v in rel_pairs.items()},
        "season_links": {},
    }
    # drills_by_year keys are tuples; stringify
    report["drills_by_year"] = {f"{int(y)}_{name}": int(n) for (y, name), n in events.groupby(["draft_year", "drill_name"]).size().items()}

    merged = seasons.merge(board[["nfl_id", "draft_year", "time_to_5"]], on="nfl_id")
    for (draft, seas), g in merged.groupby(["draft_year", "season"]):
        use = g[g.snaps >= 40]
        report["season_links"][f"{int(draft)}_{int(seas)}"] = pair(use, "time_to_5", "coverage_epa", min_n=6)

    use = board.dropna(subset=["time_to_5", "coverage_epa", "time_to_5yds"])
    report["residual_after_pedal"] = {"n": int(len(use)), "rho": None, "p": None}
    if len(use) >= 15:
        def resid(col):
            return sm.OLS(use[col], sm.add_constant(use[["time_to_5yds"]], has_constant="add")).fit().resid

        rho, p = spearmanr(resid("time_to_5"), resid("coverage_epa"))
        report["residual_after_pedal"] = {"n": int(len(use)), "rho": float(rho), "p": float(p)}

    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"]
    cov = reg[
        reg.lined_up_position.astype(str).isin(DB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ]
    sunday = kin.merge(cov[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
    sunday = sunday.groupby("nfl_id").disp_1s.mean().rename("sunday_disp").reset_index()
    board_s = board.merge(sunday, on="nfl_id", how="left")
    report["sunday"] = {
        "t5_disp": pair(board_s, "time_to_5", "sunday_disp"),
        "years": {str(int(y)): pair(g, "time_to_5", "sunday_disp", min_n=6) for y, g in board_s.groupby("draft_year")},
    }

    with open(OUT / "cb_line_drill_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
