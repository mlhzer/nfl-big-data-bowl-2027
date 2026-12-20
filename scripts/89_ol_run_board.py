"""OL run-snap board with clocks locked before outcome links.

Run snaps are regular-season OL snaps with no pass result and no pressure flag.
Locked outcomes are stuff rate, success rate, and mean yards. Clocks come from
already audited OL drills. No clock is recut after seeing these rates.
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
OL_POS = {"T", "G", "C"}
WAVE = "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"
LONG = "OL_PULL_DRILL_LONG_PULL_RIGHT"
FOLD = "OL_PULL_DRILL_FOLD_BLOCK_RIGHT"
DEEP = "OL_PULL_DRILL_DEEP_SHORT_PULL_LEFT"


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


def onset_index(s: np.ndarray) -> int:
    hit = np.where(s >= 1.0)[0]
    return int(hit[0]) if hit.size else 0


def wave_burst(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    if len(s) <= 10:
        return np.nan
    gain = s[10:] - s[:-10]
    return float(np.nanmax(gain)) if np.isfinite(gain).any() else np.nan


def time_to_5(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    onset = onset_index(s)
    t5 = np.where(s[onset:] >= 5.0)[0]
    return float(t5[0] * 0.1) if t5.size else np.nan


def disp_1s(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = num(d.s).to_numpy(float)
    x = num(d.x).to_numpy(float)
    y = num(d.y).to_numpy(float)
    onset = onset_index(s)
    end = min(onset + 10, len(d) - 1)
    if end <= onset:
        return np.nan
    step = np.hypot(np.diff(x[onset : end + 1]), np.diff(y[onset : end + 1]))
    return float(np.nansum(step))


def player_clock(tracking: pd.DataFrame, drill: str, fn, name: str) -> pd.DataFrame:
    rows = []
    sub = tracking[tracking.drill_name == drill]
    for _, g in sub.groupby("event_id"):
        rows.append({"nfl_id": int(g.nfl_id.iloc[0]), name: fn(g)})
    if not rows:
        return pd.DataFrame(columns=["nfl_id", name])
    return pd.DataFrame(rows).groupby("nfl_id")[name].mean().reset_index()


def year_links(df, feat, y) -> dict:
    return {str(int(year)): pair(g, feat, y, min_n=6) for year, g in df.groupby("draft_year")}


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER")].copy()

    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type.eq("REG")].copy()
    if "play_nullified_by_penalty" in reg.columns:
        reg = reg[~as_bool(reg.play_nullified_by_penalty)].copy()
    ol = reg[reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    run = ol[ol.pass_result.isna() & ol.pressure_allowed.isna()].copy()
    run["yards_gained"] = num(run.yards_gained)
    board = run.groupby("nfl_id").agg(
        run_snaps=("play_id", "size"),
        mean_yards=("yards_gained", "mean"),
        stuff_rate=("yards_gained", lambda s: float((s <= 0).mean())),
        success_rate=("yards_gained", lambda s: float((s >= 4).mean())),
    )
    left = players.merge(combine, on=["nfl_id", "draft_year"], how="left")
    left["draft_pick"] = num(left["draft_overall_pick"]).fillna(270)
    ol40 = left.merge(board, on="nfl_id", how="left")
    ol40 = ol40[(ol40.combine_position == "OL") & (ol40.run_snaps.fillna(0) >= 40)].copy()

    clocks = [
        (WAVE, wave_burst, "wave_burst"),
        (LONG, time_to_5, "long_t5"),
        (FOLD, disp_1s, "fold_disp"),
        (DEEP, disp_1s, "deep_disp"),
    ]
    for drill, fn, name in clocks:
        ol40 = ol40.merge(player_clock(tracking, drill, fn, name), on="nfl_id", how="left")

    outcomes = ["stuff_rate", "success_rate", "mean_yards"]
    report = {
        "run_rows": int(len(run)),
        "run_players": int(run.nfl_id.nunique()),
        "ol40_n": int(len(ol40)),
        "forty": {y: pair(ol40, "forty", y) for y in outcomes},
    }
    for _, _, name in clocks:
        report[name] = {
            "n": int(ol40[name].notna().sum()),
            "vs_forty": pair(ol40, name, "forty"),
            "outcomes": {
                y: {
                    "raw": pair(ol40, name, y),
                    "residual": residual(ol40, name, y, ["forty", "combine_weight", "combine_height", "draft_pick"]),
                    "years": year_links(ol40, name, y),
                }
                for y in outcomes
            },
        }
    OUT.mkdir(exist_ok=True)
    (OUT / "ol_run_board.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
