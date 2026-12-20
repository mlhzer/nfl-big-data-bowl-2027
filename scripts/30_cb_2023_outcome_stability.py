"""Diagnose the 2023 CB miss with season-split coverage outcomes and year stability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
DB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def iqr(s):
    x = num(s).dropna()
    if len(x) < 4:
        return None
    return float(x.quantile(0.75) - x.quantile(0.25))


def coverage_seasons() -> pd.DataFrame:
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
    cov["completed"] = cov.pass_result.astype(str).eq("C").astype(float)
    cov["man"] = cov.coverage_assignment.astype(str).eq("MAN")
    man = cov[cov.man].groupby(["nfl_id", "season"]).agg(man_comp=("completed", "mean"), man_snaps=("play_id", "size"))
    base = cov.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"),
        coverage_epa=("epa", "mean"),
        completion_allowed=("completed", "mean"),
        man_share=("man", "mean"),
    )
    return base.join(man, how="left").reset_index()


def sunday_disp() -> pd.DataFrame:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"]
    cov = reg[
        reg.lined_up_position.astype(str).isin(DB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ][["game_id", "play_id", "nfl_id", "season"]].copy()
    kcols = [c for c in kin.columns if c in {"game_id", "play_id", "nfl_id", "disp_1s", "first_second_disp"}]
    # Prefer known first-second displacement column if present.
    disp_col = None
    for cand in ["disp_1s", "first_second_disp", "path_1s", "distance_1s"]:
        if cand in kin.columns:
            disp_col = cand
            break
    if disp_col is None:
        # Fall back to the column used by earlier Sunday scripts if named differently.
        extra = [c for c in kin.columns if "1" in c and ("disp" in c or "path" in c or "yd" in c)]
        disp_col = extra[0] if extra else None
    if disp_col is None:
        return pd.DataFrame(columns=["nfl_id", "season", "sunday_disp_1s", "sunday_snaps"])
    m = cov.merge(kin[["game_id", "play_id", "nfl_id", disp_col]], on=["game_id", "play_id", "nfl_id"], how="inner")
    m[disp_col] = num(m[disp_col])
    out = m.groupby(["nfl_id", "season"]).agg(
        sunday_disp_1s=(disp_col, "mean"),
        sunday_snaps=("play_id", "size"),
    ).reset_index()
    return out


def main() -> None:
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    events = pd.read_parquet(OUT / "combine_event_features.parquet")
    feat = (
        events[events.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"]
        .groupby("nfl_id")[["time_to_5yds", "burst_1s"]]
        .mean()
        .reset_index()
    )
    # Attempt-level reliability of time-to-5.
    ev = events[events.drill_name == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"][
        ["nfl_id", "event_id", "attempt", "time_to_5yds"]
    ].copy()
    ev["attempt"] = num(ev.attempt)
    ev["time_to_5yds"] = num(ev.time_to_5yds)
    seasons = coverage_seasons()
    sunday = sunday_disp()

    report = {
        "career_sample": {},
        "season_links": {},
        "year_to_year": {},
        "measurement": {},
        "kin_columns_used": {},
    }

    for year, g in cb.groupby("draft_year"):
        report["career_sample"][str(int(year))] = {
            "n": int(len(g)),
            "iqr_time_to_5": iqr(g.time_to_5yds),
            "iqr_epa": iqr(g.coverage_epa),
            "median_snaps": float(g.cov_pass_snaps.median()),
            "t5_epa": pair(g, "time_to_5yds", "coverage_epa", min_n=6),
            "t5_comp": pair(g, "time_to_5yds", "completion_allowed", min_n=6),
        }

    base = cb.merge(feat, on="nfl_id", how="left", suffixes=("", "_feat"))
    if "time_to_5yds_feat" in base.columns:
        base["time_to_5yds"] = base["time_to_5yds"].fillna(base["time_to_5yds_feat"])

    merged = seasons.merge(base[["nfl_id", "draft_year", "time_to_5yds", "display_name"]], on="nfl_id", how="inner")
    if len(sunday):
        merged = merged.merge(sunday, on=["nfl_id", "season"], how="left")

    for (draft, seas), g in merged.groupby(["draft_year", "season"]):
        use = g[g.snaps >= 40]
        rec = {
            "t5_epa": pair(use, "time_to_5yds", "coverage_epa", min_n=6),
            "t5_comp": pair(use, "time_to_5yds", "completion_allowed", min_n=6),
            "median_snaps": float(use.snaps.median()) if len(use) else None,
            "iqr_epa": iqr(use.coverage_epa),
            "median_man_share": float(use.man_share.median()) if len(use) else None,
        }
        if "sunday_disp_1s" in use.columns:
            rec["t5_sunday"] = pair(use.dropna(subset=["sunday_disp_1s"]), "time_to_5yds", "sunday_disp_1s", min_n=6)
            rec["sunday_epa"] = pair(use.dropna(subset=["sunday_disp_1s"]), "sunday_disp_1s", "coverage_epa", min_n=6)
        report["season_links"][f"{int(draft)}_{int(seas)}"] = rec

    for draft, first, second in [(2023, 2023, 2024), (2023, 2024, 2025), (2023, 2023, 2025), (2024, 2024, 2025)]:
        a = merged[(merged.draft_year == draft) & (merged.season == first) & (merged.snaps >= 40)]
        b = merged[(merged.draft_year == draft) & (merged.season == second) & (merged.snaps >= 40)]
        both = a.merge(b, on="nfl_id", suffixes=(f"_{first}", f"_{second}"))
        t5col = f"time_to_5yds_{first}" if f"time_to_5yds_{first}" in both.columns else "time_to_5yds"
        report["year_to_year"][f"{draft}_{first}_to_{second}"] = {
            "n": int(len(both)),
            "epa": pair(both, f"coverage_epa_{first}", f"coverage_epa_{second}"),
            "comp": pair(both, f"completion_allowed_{first}", f"completion_allowed_{second}"),
            f"t5_epa_{first}": pair(both, t5col, f"coverage_epa_{first}"),
            f"t5_epa_{second}": pair(both, t5col, f"coverage_epa_{second}"),
        }

    # Attempt reliability within class.
    rel_rows = []
    for nfl_id, g in ev.groupby("nfl_id"):
        g = g.sort_values(["attempt", "event_id"])
        vals = g.time_to_5yds.dropna().to_numpy()
        if len(vals) >= 2:
            rel_rows.append(
                {
                    "nfl_id": int(nfl_id),
                    "a": float(vals[0]),
                    "b": float(vals[1]),
                    "n_att": int(len(vals)),
                    "absdiff": float(abs(vals[0] - vals[1])),
                }
            )
    rel = pd.DataFrame(rel_rows)
    rel = rel.merge(cb[["nfl_id", "draft_year"]], on="nfl_id", how="inner")
    report["measurement"]["attempt_reliability"] = {
        "all": pair(rel, "a", "b"),
        "years": {str(int(y)): pair(g, "a", "b", min_n=6) for y, g in rel.groupby("draft_year")},
        "median_absdiff_years": {str(int(y)): float(g.absdiff.median()) for y, g in rel.groupby("draft_year")},
    }

    # Career reconstruction check against the CB board.
    career = (
        seasons.groupby("nfl_id")
        .apply(
            lambda g: pd.Series(
                {
                    "career_snaps": g.snaps.sum(),
                    "career_epa": np.average(g.coverage_epa, weights=g.snaps),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    chk = cb.merge(career, on="nfl_id")
    report["career_reconstruction"] = {
        "n": int(len(chk)),
        "epa_corr": pair(chk, "coverage_epa", "career_epa"),
        "max_abs_epa_diff": float((chk.coverage_epa - chk.career_epa).abs().max()),
        "max_abs_snap_diff": float((chk.cov_pass_snaps - chk.career_snaps).abs().max()),
    }

    # High-snap 2023 career check: does the miss survive more snaps?
    y23 = cb[cb.draft_year == 2023]
    report["measurement"]["y2023_high_snaps"] = {
        "ge_80": pair(y23[y23.cov_pass_snaps >= 80], "time_to_5yds", "coverage_epa", min_n=6),
        "ge_200": pair(y23[y23.cov_pass_snaps >= 200], "time_to_5yds", "coverage_epa", min_n=6),
    }

    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    report["kin_columns_used"] = {"columns": list(kin.columns), "sunday_rows": int(len(sunday))}

    board = cb[cb.draft_year == 2023][
        ["display_name", "cov_pass_snaps", "time_to_5yds", "coverage_epa", "completion_allowed"]
    ].sort_values("time_to_5yds")
    report["board_2023"] = board.to_dict(orient="records")

    with open(OUT / "cb_2023_outcome_stability_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    slim = {k: report[k] for k in report if k != "board_2023"}
    print(json.dumps(slim, indent=2))
    print(board.to_string(index=False))


if __name__ == "__main__":
    main()
