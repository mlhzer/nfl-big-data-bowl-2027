"""Data-quality audit: units, missingness, drill inventory, join coverage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def read(name: str) -> pl.DataFrame:
    pq = PROCESSED / name.replace(".csv", ".parquet")
    if pq.exists():
        return pl.read_parquet(pq)
    return pl.read_csv(RAW / name, infer_schema_length=10_000, ignore_errors=True)


def audit_dis_units(combine: pl.DataFrame, game: pl.DataFrame) -> dict:
    forty = combine.filter(
        (pl.col("drill_type") == "FORTY_YARD_DASH") & (pl.col("entity_type") == "PLAYER")
    )
    sample_events = forty.select("event_id").unique().head(40)["event_id"].to_list()
    ratios = []
    for eid in sample_events:
        tr = forty.filter(pl.col("event_id") == eid).sort("time")
        if tr.height < 5:
            continue
        x = tr["x"].to_numpy()
        y = tr["y"].to_numpy()
        dis = tr["dis"].to_numpy()
        step = np.hypot(np.diff(x), np.diff(y))
        path_xy = float(np.nansum(step))
        path_dis = float(np.nansum(dis[1:]))
        if path_xy > 5:
            ratios.append(path_dis / path_xy)
    game_fast = game.filter(pl.col("s") > 3).head(50_000)
    game_ratio = None
    if game_fast.height > 100:
        # Compare consecutive frames within a play-player is expensive; use a cheap proxy
        # on a small sample of plays.
        keys = game_fast.select(["game_id", "play_id", "nfl_id"]).unique().head(30)
        grows = []
        for row in keys.iter_rows(named=True):
            tr = game.filter(
                (pl.col("game_id") == row["game_id"])
                & (pl.col("play_id") == row["play_id"])
                & (pl.col("nfl_id") == row["nfl_id"])
            ).sort("time")
            if tr.height < 8:
                continue
            x = tr["x"].to_numpy()
            y = tr["y"].to_numpy()
            dis = tr["dis"].to_numpy()
            s = tr["s"].to_numpy()
            step = np.hypot(np.diff(x), np.diff(y))
            mask = s[1:] > 3
            if mask.sum() < 3:
                continue
            grows.append(float(np.nanmedian(dis[1:][mask] / np.clip(step[mask], 1e-6, None))))
        game_ratio = float(np.median(grows)) if grows else None
    return {
        "combine_forty_dis_over_xy_median": float(np.median(ratios)) if ratios else None,
        "combine_forty_n": len(ratios),
        "game_dis_over_xy_median": game_ratio,
        "expected_if_combine_dis_metres": 0.9144,
    }


def main() -> None:
    players = read("players.csv")
    combine_res = read("combine_results.csv")
    combine_tr = read("combine_tracking.csv")
    plays = read("player_play.csv")
    games = read("games.csv")
    career = read("player_career_successes.csv")
    game_tr = read("game_tracking_2023.csv")

    report: dict = {
        "n_players": players.height,
        "players_by_year": players.group_by("draft_year").len().sort("draft_year").to_dicts(),
        "players_by_pos": players.group_by("nfl_position").len().sort("len", descending=True).to_dicts(),
        "combine_results_n": combine_res.height,
        "combine_tracking_rows": combine_tr.height,
        "combine_events": combine_tr["event_id"].n_unique(),
        "combine_drill_types": combine_tr.group_by("drill_type").agg(
            pl.len().alias("rows"),
            pl.col("event_id").n_unique().alias("events"),
            pl.col("nfl_id").n_unique().alias("players"),
        ).sort("events", descending=True).to_dicts(),
        "combine_drill_names": combine_tr.group_by(["drill_type", "drill_name"]).agg(
            pl.col("event_id").n_unique().alias("events"),
            pl.col("nfl_id").n_unique().alias("players"),
        ).sort("events", descending=True).to_dicts(),
        "player_play_rows": plays.height,
        "games_n": games.height,
        "career_n": career.height,
        "game_tracking_2023_rows": game_tr.height,
        "combine_results_nulls": {
            c: int(combine_res[c].null_count()) for c in combine_res.columns
        },
        "join_coverage": {
            "players_with_combine_results": int(
                players.join(combine_res.select("nfl_id").unique(), on="nfl_id", how="inner").height
            ),
            "players_with_combine_tracking": int(
                players.join(
                    combine_tr.filter(pl.col("nfl_id").is_not_null()).select("nfl_id").unique(),
                    on="nfl_id",
                    how="inner",
                ).height
            ),
            "players_with_plays": int(
                players.join(plays.select("nfl_id").unique(), on="nfl_id", how="inner").height
            ),
        },
    }
    report["dis_units"] = audit_dis_units(combine_tr, game_tr)

    out_path = OUT / "data_audit.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["n_players", "combine_events", "join_coverage", "dis_units"]}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
