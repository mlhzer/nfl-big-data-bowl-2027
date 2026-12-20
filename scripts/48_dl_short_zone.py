"""DL SHORT_ZONE_BREAKS clocks. Tracking exists for 2023-2024 only."""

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
RUSH_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
EDGE = {"DE", "OLB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def increment(df, feat, y, controls):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < 15:
        return {"n": int(len(use))}
    def resid(col):
        return sm.OLS(use[col], sm.add_constant(use[controls], has_constant="add")).fit().resid
    rho, p = spearmanr(resid(feat), resid(y))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[
        (tracking.entity_type == "PLAYER")
        & (tracking.drill_name == "SHORT_ZONE_BREAKS")
        & (tracking.drill_type == "SKILL_DRILLS_DL")
    ]
    recs = []
    for _, g in tracking.groupby("event_id"):
        d = g.sort_values("time")
        s = d.s.to_numpy(float)
        x = d.x.to_numpy(float)
        y = d.y.to_numpy(float)
        onset = 0
        hit = np.where(s >= 1.0)[0]
        if hit.size:
            onset = int(hit[0])
        end = min(onset + 10, len(s) - 1)
        # Gather-aligned onset: first rise through 1 yd/s after the first frame below 1 yd/s.
        gather = np.where(s < 1.0)[0]
        g0 = int(gather[0]) if gather.size else 0
        ghit = np.where(s[g0:] >= 1.0)[0]
        gonset = g0 + int(ghit[0]) if ghit.size else g0
        gend = min(gonset + 10, len(s) - 1)
        recs.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "draft_year": int(d.draft_year.iloc[0]),
                "attempt": int(pd.to_numeric(d.attempt.iloc[0], errors="coerce") or 1),
                "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan,
                "disp_gather": float(np.hypot(x[gend] - x[gonset], y[gend] - y[gonset])) if gend > gonset else np.nan,
                "start_speed": float(s[0]),
                "peak": float(np.nanmax(s)),
            }
        )
    events = pd.DataFrame(recs)
    rel = []
    for _, g in events.sort_values("attempt").groupby("nfl_id"):
        if len(g) >= 2:
            rel.append({"a": float(g.disp_1s.iloc[0]), "b": float(g.disp_1s.iloc[1])})
    player = events.groupby("nfl_id")[["disp_1s", "disp_gather", "peak"]].mean().reset_index()

    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    board = outcomes.merge(player, on="nfl_id")
    board["draft_pick"] = num(board["draft_overall_pick"]).fillna(270)
    dl = board[(board.combine_position == "DL") & (board.rush_snaps.fillna(0) >= 40)].copy()
    controls = ["forty", "combine_weight", "combine_height", "draft_pick"]

    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    reg = plays[
        (plays.season_type == "REG")
        & plays.player_get_off.notna()
        & plays.lined_up_position.astype(str).isin(RUSH_POS)
    ]
    sunday = (
        kin.merge(reg[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
        .groupby("nfl_id")
        .disp_1s.mean()
        .rename("sunday_disp")
        .reset_index()
    )
    dl = dl.merge(sunday, on="nfl_id", how="left")

    report = {
        "years_available": sorted(int(y) for y in events.draft_year.unique()),
        "n_events": int(len(events)),
        "n_players": int(events.nfl_id.nunique()),
        "attempts_per_player": {str(int(k)): int(v) for k, v in events.groupby("nfl_id").size().value_counts().to_dict().items()},
        "attempt_reliability_disp": pair(pd.DataFrame(rel), "a", "b"),
        "n_dl40": int(len(dl)),
        "disp_get_off": pair(dl, "disp_1s", "mean_get_off"),
        "disp_pressure": pair(dl, "disp_1s", "pressure_rate_def"),
        "disp_forty": pair(dl, "disp_1s", "forty"),
        "disp_sunday": pair(dl, "disp_1s", "sunday_disp"),
        "increment_get_off": increment(dl, "disp_1s", "mean_get_off", controls),
        "increment_pressure": increment(dl, "disp_1s", "pressure_rate_def", controls),
        "edge": {
            "n": int(dl.nfl_position.isin(EDGE).sum()),
            "disp_get_off": pair(dl[dl.nfl_position.isin(EDGE)], "disp_1s", "mean_get_off"),
            "disp_pressure": pair(dl[dl.nfl_position.isin(EDGE)], "disp_1s", "pressure_rate_def"),
        },
        "years": {
            str(int(y)): {
                "disp_get_off": pair(g, "disp_1s", "mean_get_off", min_n=6),
                "disp_pressure": pair(g, "disp_1s", "pressure_rate_def", min_n=6),
            }
            for y, g in dl.groupby("draft_year")
        },
        "n_events_start_ge_2": int((events.start_speed >= 2.0).sum()),
        "gather_repair": {
            "disp_get_off": pair(dl, "disp_gather", "mean_get_off"),
            "disp_pressure": pair(dl, "disp_gather", "pressure_rate_def"),
            "disp_forty": pair(dl, "disp_gather", "forty"),
            "years": {
                str(int(y)): {
                    "disp_get_off": pair(g, "disp_gather", "mean_get_off", min_n=6),
                    "disp_pressure": pair(g, "disp_gather", "pressure_rate_def", min_n=6),
                }
                for y, g in dl.groupby("draft_year")
            },
        },
        "holdout_2025": {},
        "loo_disp_pressure": {},
        "season_links": {},
    }

    loo = []
    for i in dl.index:
        rec = pair(dl.drop(i), "disp_1s", "pressure_rate_def")
        if rec["rho"] is not None:
            loo.append(rec["rho"])
    report["loo_disp_pressure"] = {"rho_min": float(min(loo)), "rho_max": float(max(loo)), "all_positive": all(r > 0 for r in loo)}

    plays_season = pd.read_parquet(PROC / "player_play.parquet")
    games_season = pd.read_parquet(PROC / "games.parquet")
    plays_season = plays_season.merge(games_season[["game_id", "season", "season_type"]], on="game_id")
    rush = plays_season[
        (plays_season.season_type == "REG")
        & plays_season.player_get_off.notna()
        & plays_season.lined_up_position.astype(str).isin(RUSH_POS)
    ].copy()
    rush["got_pressure"] = rush.time_to_pressure.notna() | num(rush.sack).fillna(0).gt(0)
    season = rush.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"), get_off=("player_get_off", "mean"), pressure=("got_pressure", "mean")
    ).reset_index()
    merged = season.merge(dl[["nfl_id", "draft_year", "disp_1s"]], on="nfl_id")
    merged = merged[merged.snaps >= 40]
    for (draft, seas), g in merged.groupby(["draft_year", "season"]):
        report["season_links"][f"{int(draft)}_{int(seas)}"] = {
            "pressure": pair(g, "disp_1s", "pressure", min_n=6),
            "get_off": pair(g, "disp_1s", "get_off", min_n=6),
        }

    # 2025 renamed the drill. INSIDE is the locked analogue because its trace keeps the break-and-recover pattern.
    def disp_2025(drill):
        sub = pd.read_parquet(PROC / "combine_tracking.parquet")
        sub = sub[(sub.entity_type == "PLAYER") & (sub.drill_type == "SKILL_DRILLS_DL") & (sub.drill_name == drill)]
        rows = []
        for _, g in sub.groupby("event_id"):
            d = g.sort_values("time")
            s = d.s.to_numpy(float)
            x = d.x.to_numpy(float)
            y = d.y.to_numpy(float)
            onset = 0
            hit = np.where(s >= 1.0)[0]
            if hit.size:
                onset = int(hit[0])
            end = min(onset + 10, len(s) - 1)
            rows.append(
                {
                    "nfl_id": int(d.nfl_id.iloc[0]),
                    "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan,
                }
            )
        player_2025 = pd.DataFrame(rows).groupby("nfl_id").disp_1s.mean().reset_index()
        board_2025 = outcomes.merge(player_2025, on="nfl_id")
        board_2025 = board_2025[
            (board_2025.combine_position == "DL")
            & (board_2025.rush_snaps.fillna(0) >= 40)
            & (board_2025.draft_year == 2025)
        ]
        return {
            "n_tracked": int(player_2025.nfl_id.nunique()),
            "disp_get_off": pair(board_2025, "disp_1s", "mean_get_off", min_n=6),
            "disp_pressure": pair(board_2025, "disp_1s", "pressure_rate_def", min_n=6),
        }

    report["holdout_2025"] = {
        "locked_analogue": "SHORT_ZONE_BREAK_INSIDE",
        "inside": disp_2025("SHORT_ZONE_BREAK_INSIDE"),
        "forward_separate_clock": disp_2025("SHORT_ZONE_BREAK_FORWARD"),
    }
    with open(OUT / "dl_short_zone_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
