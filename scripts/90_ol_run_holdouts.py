"""Follow-up holdouts for the OL run-success companion.

Wave burst vs run success is a companion check. Sack rate stays the OL primary.
Do not switch the primary after seeing these rates.
"""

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
OL_POS = {"T", "G", "C"}
WAVE = "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"])


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def wave_burst(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    if len(s) <= 10:
        return np.nan
    gain = s[10:] - s[:-10]
    return float(np.nanmax(gain)) if np.isfinite(gain).any() else np.nan


def leave_one(df, a, b) -> dict:
    d = df[[a, b, "nfl_id"]].dropna()
    rhos = []
    for nfl_id in d.nfl_id:
        sub = d[d.nfl_id != nfl_id]
        rho, _ = spearmanr(sub[a], sub[b])
        rhos.append(float(rho))
    return {"n": int(len(d)), "min": min(rhos), "max": max(rhos)} if rhos else {"n": 0, "min": None, "max": None}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_name.eq(WAVE)].copy()

    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    ol = reg[reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    run = ol[ol.pass_result.isna() & ol.pressure_allowed.isna()].copy()
    run["yards_gained"] = num(run.yards_gained)
    board = run.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        success_rate=("yards_gained", lambda s: float((s >= 4).mean())),
        stuff_rate=("yards_gained", lambda s: float((s <= 0).mean())),
        mean_yards=("yards_gained", "mean"),
    )
    rows = []
    for _, g in tracking.groupby("event_id"):
        rows.append({"nfl_id": int(g.nfl_id.iloc[0]), "wave_burst": wave_burst(g)})
    burst = pd.DataFrame(rows).groupby("nfl_id").wave_burst.mean().reset_index()
    left = players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
    ol40 = left.merge(board, on="nfl_id").merge(burst, on="nfl_id", how="left")
    ol40 = ol40[(ol40.combine_position == "OL") & (ol40.run_snaps >= 40)].copy()

    pos = {}
    for name, g in ol40.groupby("nfl_position"):
        pos[str(name)] = pair(g, "wave_burst", "success_rate", min_n=8)
    years_pos = {}
    for (year, name), g in ol40.groupby(["draft_year", "nfl_position"]):
        years_pos[f"{int(year)}_{name}"] = pair(g, "wave_burst", "success_rate", min_n=6)

    # Within-team check: residualize success on team-season mean among these OL snaps.
    team = (
        run.groupby(["season", "team_abbr"])
        .yards_gained.apply(lambda s: float((s >= 4).mean()))
        .rename("team_success")
        .reset_index()
    )
    player_team = (
        run.groupby(["nfl_id", "season", "team_abbr"])
        .yards_gained.apply(lambda s: float((s >= 4).mean()))
        .rename("player_success")
        .reset_index()
        .merge(team, on=["season", "team_abbr"])
    )
    player_team["adj_success"] = player_team.player_success - player_team.team_success
    adj = player_team.groupby("nfl_id").adj_success.mean().reset_index()
    ol40 = ol40.merge(adj, on="nfl_id", how="left")

    named = ol40.sort_values("wave_burst")[["display_name", "draft_year", "nfl_position", "wave_burst", "success_rate", "run_snaps"]]
    report = {
        "n": int(len(ol40)),
        "success_iqr": float(ol40.success_rate.quantile(0.75) - ol40.success_rate.quantile(0.25)),
        "burst_iqr": float(ol40.wave_burst.quantile(0.75) - ol40.wave_burst.quantile(0.25)),
        "positions": pos,
        "year_position": years_pos,
        "leave_one": leave_one(ol40, "wave_burst", "success_rate"),
        "team_adjusted": pair(ol40, "wave_burst", "adj_success"),
        "low_burst": named.head(5).to_dict(orient="records"),
        "high_burst": named.tail(5).to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
