"""Leave-one-player and team-adjusted checks for the locked OL wave burst.

Primary stays 1.0 s burst vs sack rate on Combine OL with ≥40 pass-block
snaps. Do not switch clocks or outcomes after seeing these holdouts.
"""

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
WAVE = "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"
OL_POS = {"T", "G", "C"}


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


def residual(df, feat, y, controls, min_n=15):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < min_n:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def leave_one(df, a, b) -> dict:
    d = df[[a, b, "nfl_id"]].dropna()
    rhos = []
    worst = None
    for nfl_id in d.nfl_id:
        sub = d[d.nfl_id != nfl_id]
        rho, _ = spearmanr(sub[a], sub[b])
        rhos.append((float(rho), int(nfl_id)))
    if not rhos:
        return {"n": 0}
    rhos_only = [r for r, _ in rhos]
    worst = max(rhos, key=lambda x: x[0])
    best = min(rhos, key=lambda x: x[0])
    return {
        "n": int(len(d)),
        "min": min(rhos_only),
        "max": max(rhos_only),
        "drop_weakest_id": worst[1],
        "drop_strongest_id": best[1],
    }


def wave_burst(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    if len(s) <= 10:
        return np.nan
    gain = s[10:] - s[:-10]
    return float(np.nanmax(gain)) if np.isfinite(gain).any() else np.nan


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_name.eq(WAVE)].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    rows = []
    for _, g in tracking.groupby("event_id"):
        rows.append({"nfl_id": int(g.nfl_id.iloc[0]), "burst_1s": wave_burst(g)})
    feats = pd.DataFrame(rows).groupby("nfl_id").burst_1s.mean().reset_index()
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    ol["sack_allowed"] = num(ol.sack_allowed)
    team = ol.groupby(["season", "team_abbr"]).sack_allowed.mean().rename("team_sack").reset_index()
    player_team = (
        ol.groupby(["nfl_id", "season", "team_abbr"]).sack_allowed.mean().rename("player_sack").reset_index()
        .merge(team, on=["season", "team_abbr"])
    )
    player_team["adj_sack"] = player_team.player_sack - player_team.team_sack
    adj = player_team.groupby("nfl_id").adj_sack.mean().rename("adj_sack")
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    left["draft_pick"] = num(left.draft_overall_pick).fillna(270)
    board = (
        left.merge(outcomes[["nfl_id", "pass_block_snaps", "sack_rate", "pressure_rate"]], on="nfl_id", how="left")
        .merge(feats, on="nfl_id", how="left")
        .merge(adj, on="nfl_id", how="left")
    )
    ol40 = board[(board.combine_position == "OL") & (board.pass_block_snaps.fillna(0) >= 40)].copy()
    names = ol40.set_index("nfl_id").display_name
    lo = leave_one(ol40, "burst_1s", "sack_rate")
    if lo.get("n"):
        lo["drop_weakest_name"] = str(names.get(lo["drop_weakest_id"], lo["drop_weakest_id"]))
        lo["drop_strongest_name"] = str(names.get(lo["drop_strongest_id"], lo["drop_strongest_id"]))
    report = {
        "n": int(len(ol40)),
        "burst_sack": pair(ol40, "burst_1s", "sack_rate"),
        "burst_pressure": pair(ol40, "burst_1s", "pressure_rate"),
        "burst_iqr": float(ol40.burst_1s.quantile(0.75) - ol40.burst_1s.quantile(0.25)),
        "leave_one_sack": lo,
        "leave_one_pressure": leave_one(ol40, "burst_1s", "pressure_rate"),
        "years_leave_one_sack": {
            str(int(y)): leave_one(g, "burst_1s", "sack_rate") for y, g in ol40.groupby("draft_year")
        },
        "positions_leave_one_sack": {
            str(p): leave_one(g, "burst_1s", "sack_rate") for p, g in ol40.groupby("nfl_position")
        },
        "team_adjusted_sack": pair(ol40, "burst_1s", "adj_sack"),
        "sack_after_controls": residual(
            ol40, "burst_1s", "sack_rate", ["forty", "combine_weight", "combine_height", "draft_pick"]
        ),
        "named_high": ol40.sort_values("burst_1s")[
            ["display_name", "draft_year", "nfl_position", "burst_1s", "sack_rate"]
        ]
        .tail(3)
        .to_dict(orient="records"),
        "named_low": ol40.sort_values("burst_1s")[
            ["display_name", "draft_year", "nfl_position", "burst_1s", "sack_rate"]
        ]
        .head(3)
        .to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
