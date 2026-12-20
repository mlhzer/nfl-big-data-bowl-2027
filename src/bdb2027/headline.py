"""Headline recomputation for the public notebook.

Uses local processed parquet when present. On Kaggle, falls back to the
competition CSVs under /kaggle/input. Sunday boards use precomputed play
kinematics when that artifact exists.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data" / "processed").exists() or (parent / "data" / "raw").exists():
            return parent
        if (parent / "src" / "bdb2027" / "headline.py").exists() and parent.name != "notebooks":
            return parent
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.exists():
        return kaggle_working
    return here.parents[2]


ROOT = _repo_root()
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
KAGGLE = Path("/kaggle/input/nfl-big-data-bowl-2027")
KAGGLE_NESTED = KAGGLE / "nfl-big-data-bowl-2027"

OL_POS = {"T", "G", "C"}
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}
CB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}
EDGE = {"DE", "OLB"}
FIVE = "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"


def _candidate_csvs(stem: str) -> list[Path]:
    names = [
        RAW,
        KAGGLE,
        KAGGLE_NESTED,
        Path("/kaggle/input"),
        Path("/kaggle/input/competitions/nfl-big-data-bowl-2027"),
        Path("/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027"),
    ]
    found: list[Path] = []
    for folder in names:
        if not folder.exists():
            continue
        direct = folder / f"{stem}.csv"
        if direct.exists():
            found.append(direct)
        nested = folder / "nfl-big-data-bowl-2027" / f"{stem}.csv"
        if nested.exists():
            found.append(nested)
        if folder == Path("/kaggle/input"):
            found.extend(sorted(folder.rglob(f"{stem}.csv")))
    # Keep order, drop duplicates.
    out = []
    seen = set()
    for path in found:
        key = str(path.resolve()) if path.exists() else str(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _read_table(stem: str) -> pd.DataFrame:
    parquet = PROC / f"{stem}.parquet"
    if parquet.exists():
        return pd.read_parquet(parquet)
    for csv in _candidate_csvs(stem):
        return pd.read_csv(csv, na_values=["NA"])
    raise FileNotFoundError(stem)


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def ols_resid(y, X):
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    design = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def residual_pair(df, feat, y, controls, min_n=15):
    cols = [feat, y, *controls]
    d = df[cols].apply(num).dropna()
    if len(d) < min_n or d[feat].nunique() < 3 or d[y].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rx = ols_resid(d[feat].to_numpy(), d[controls].to_numpy())
    ry = ols_resid(d[y].to_numpy(), d[controls].to_numpy())
    rho, p = spearmanr(rx, ry)
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def leftover_names(df, n=2):
    rows = []
    for edge_flag, role in ((1, "EDGE"), (0, "Interior")):
        g = df[df.edge == edge_flag].copy()
        if g.empty:
            continue
        med = float(g.forty.median())
        hidden = g[(g.forty > med) & (g.get_off_resid < 0)].sort_values("get_off_resid")
        slow = g[(g.forty < med) & (g.get_off_resid > 0)].sort_values("get_off_resid", ascending=False)
        for kind, board in (("leftover-fast", hidden), ("leftover-slow", slow)):
            for _, row in board.head(n).iterrows():
                rows.append(
                    {
                        "display_name": str(row.display_name),
                        "role": role,
                        "kind": kind,
                        "forty": round(float(row.forty), 2),
                        "mean_get_off": round(float(row.mean_get_off), 3),
                        "sunday_disp": round(float(row.sunday_disp), 2),
                        "get_off_resid": round(float(row.get_off_resid), 3),
                    }
                )
    return rows


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "y", "yes"])


def forty_time(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    step = np.hypot(np.diff(x[onset:], prepend=x[onset]), np.diff(y[onset:], prepend=y[onset]))
    step[0] = 0.0
    dist = np.cumsum(step)
    for i in range(1, len(dist)):
        if dist[i] >= 40.0:
            prev = dist[i - 1]
            frac = 0.0 if dist[i] == prev else (40.0 - prev) / (dist[i] - prev)
            return float((i - 1 + frac) * 0.1)
    return np.nan


def wave_burst(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    if len(s) <= 10:
        return np.nan
    gain = s[10:] - s[:-10]
    return float(np.nanmax(gain)) if np.isfinite(gain).any() else np.nan


def onset_time_to_5(g: pd.DataFrame) -> float:
    d = g.sort_values("time")
    s = d.s.to_numpy(float)
    onset = 0
    hit = np.where(s >= 1.0)[0]
    if hit.size:
        onset = int(hit[0])
    t5 = np.where(s[onset:] >= 5.0)[0]
    return float(t5[0] * 0.1) if t5.size else np.nan


def load_frames() -> dict[str, pd.DataFrame]:
    tracking = _read_table("combine_tracking")
    tracking = tracking[tracking.entity_type == "PLAYER"].copy()
    return {
        "tracking": tracking,
        "players": _read_table("players"),
        "combine": _read_table("combine_results"),
        "plays": _read_table("player_play"),
        "games": _read_table("games"),
    }


def outcome_boards(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    plays = frames["plays"].merge(frames["games"][["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"].copy()
    for c in ["sack_allowed", "player_get_off", "expected_points_added", "sack", "time_to_pressure"]:
        if c in reg.columns:
            reg[c] = num(reg[c])
    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    ol["pressure"] = as_bool(ol.pressure_allowed)
    ol_board = ol.groupby("nfl_id").agg(
        pass_block_snaps=("play_id", "size"),
        sack_rate=("sack_allowed", "mean"),
        pressure_rate=("pressure", "mean"),
    )
    rush = reg[reg.player_get_off.notna() & reg.lined_up_position.astype(str).isin(DL_POS)].copy()
    rush["got_pressure"] = rush.time_to_pressure.notna() | rush.sack.fillna(0).gt(0)
    dl_board = rush.groupby("nfl_id").agg(
        rush_snaps=("play_id", "size"),
        mean_get_off=("player_get_off", "mean"),
        pressure_rate_def=("got_pressure", "mean"),
    )
    cov = reg[
        reg.lined_up_position.astype(str).isin(CB_POS)
        & reg.coverage_assignment.notna()
        & (reg.coverage_assignment.astype(str) != "NO_ASSIGNMENT")
        & reg.pass_result.notna()
    ].copy()
    cb_board = cov.groupby("nfl_id").agg(
        cov_pass_snaps=("play_id", "size"),
        coverage_epa=("expected_points_added", "mean"),
    )
    return {"reg": reg, "ol": ol_board, "dl": dl_board, "cb": cb_board}


def _game_tracking(season: int, keys: pd.DataFrame | None = None) -> pd.DataFrame | None:
    cols = ["game_id", "play_id", "nfl_id", "x", "y", "event"]
    parquet = PROC / f"game_tracking_{season}.parquet"
    if parquet.exists():
        tr = pd.read_parquet(parquet, columns=cols)
        return tr.merge(keys, on=["game_id", "play_id", "nfl_id"]) if keys is not None else tr
    for csv in _candidate_csvs(f"game_tracking_{season}"):
        parts = []
        for chunk in pd.read_csv(csv, usecols=cols, na_values=["NA"], chunksize=400_000):
            if keys is not None:
                chunk = chunk.merge(keys, on=["game_id", "play_id", "nfl_id"])
            if not chunk.empty:
                parts.append(chunk)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    return None


def _disp_1s(tr: pd.DataFrame) -> float:
    d = tr.reset_index(drop=True)
    events = d.event.astype(str).to_numpy()
    snap_idx = np.where(events == "ball_snap")[0]
    snap = int(snap_idx[0]) if snap_idx.size else 0
    x = d.x.to_numpy(float)
    y = d.y.to_numpy(float)
    post_x = x[snap:]
    post_y = y[snap:]
    if len(post_x) < 2:
        return np.nan
    step = np.clip(np.hypot(np.diff(post_x, prepend=post_x[0]), np.diff(post_y, prepend=post_y[0])), 0, 2.5)
    step[0] = 0.0
    dist = np.cumsum(step)
    return float(dist[min(10, len(dist) - 1)])


def sunday_dl_disp(rush: pd.DataFrame) -> pd.DataFrame | None:
    kin_path = OUT / "game_play_kinematics.parquet"
    keys = rush[["game_id", "play_id", "nfl_id"]].drop_duplicates()
    if kin_path.exists():
        kin = pd.read_parquet(kin_path, columns=["game_id", "play_id", "nfl_id", "disp_1s"])
        merged = kin.merge(keys, on=["game_id", "play_id", "nfl_id"])
        return merged.groupby("nfl_id").disp_1s.mean().rename("sunday_disp").reset_index()

    parts = []
    for season in (2023, 2024, 2025):
        season_keys = keys.merge(rush.loc[rush.season == season, ["game_id"]].drop_duplicates(), on="game_id")
        tr = _game_tracking(season, season_keys)
        if tr is None or tr.empty:
            continue
        rows = []
        for (game_id, play_id, nfl_id), g in tr.groupby(["game_id", "play_id", "nfl_id"], sort=False):
            rows.append({"nfl_id": int(nfl_id), "disp_1s": _disp_1s(g)})
        if rows:
            parts.append(pd.DataFrame(rows))
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True).groupby("nfl_id").disp_1s.mean().rename("sunday_disp").reset_index()


def recompute() -> dict:
    frames = load_frames()
    boards = outcome_boards(frames)
    tracking = frames["tracking"]
    players = frames["players"]
    combine = frames["combine"]

    forty_events = []
    for _, g in tracking[tracking.drill_name == "FORTY_YARD_DASH"].groupby("event_id"):
        forty_events.append({"nfl_id": int(g.nfl_id.iloc[0]), "track_forty": forty_time(g)})
    forty_player = pd.DataFrame(forty_events).groupby("nfl_id").track_forty.mean().reset_index()
    forty_board = combine[["nfl_id", "forty"]].merge(forty_player, on="nfl_id").dropna()

    wave = []
    for _, g in tracking[tracking.drill_name == FIVE].groupby("event_id"):
        wave.append({"nfl_id": int(g.nfl_id.iloc[0]), "burst_1s": wave_burst(g)})
    wave_player = pd.DataFrame(wave).groupby("nfl_id").burst_1s.mean().reset_index()
    ol = (
        players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
        .merge(boards["ol"], on="nfl_id", how="left")
        .merge(wave_player, on="nfl_id", how="left")
    )
    ol40 = ol[(ol.combine_position == "OL") & (ol.pass_block_snaps.fillna(0) >= 40)]

    t90 = []
    for _, g in tracking[tracking.drill_name == "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"].groupby("event_id"):
        t90.append({"nfl_id": int(g.nfl_id.iloc[0]), "t90": onset_time_to_5(g)})
    t90_player = pd.DataFrame(t90).groupby("nfl_id").t90.mean().reset_index()
    cb = (
        players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
        .merge(boards["cb"], on="nfl_id", how="left")
        .merge(t90_player, on="nfl_id", how="left")
    )
    # Locked CB board: nfl_position CB and >=40 coverage pass snaps.
    cb40 = cb[cb.nfl_position.eq("CB") & (cb.cov_pass_snaps.fillna(0) >= 40)]

    report = {
        "forty_vs_official": pair(forty_board, "track_forty", "forty", min_n=20),
        "ol40_n": int(len(ol40)),
        "ol_burst_sack": pair(ol40, "burst_1s", "sack_rate"),
        "ol_forty_sack": pair(ol40, "forty", "sack_rate"),
        "ol_years_burst_sack": {str(int(y)): pair(g, "burst_1s", "sack_rate", min_n=6) for y, g in ol40.groupby("draft_year")},
        "cb40_n": int(len(cb40)),
        "cb_t90_epa": pair(cb40, "t90", "coverage_epa"),
        "cb_forty_epa": pair(cb40, "forty", "coverage_epa"),
        "cb_years_t90_epa": {str(int(y)): pair(g, "t90", "coverage_epa", min_n=6) for y, g in cb40.groupby("draft_year")},
    }

    rush = boards["reg"][
        boards["reg"].player_get_off.notna() & boards["reg"].lined_up_position.astype(str).isin(DL_POS)
    ]
    sunday = sunday_dl_disp(rush)
    if sunday is not None:
        dl = (
            players.merge(combine[["nfl_id", "combine_position", "forty"]], on="nfl_id", how="left")
            .merge(boards["dl"], on="nfl_id", how="left")
            .merge(sunday, on="nfl_id", how="left")
        )
        dl40 = dl[(dl.combine_position == "DL") & (dl.rush_snaps.fillna(0) >= 40)]
        edge = dl40[dl40.nfl_position.isin(EDGE)]
        report["dl40_n"] = int(len(dl40))
        report["sunday_dl_disp_get_off"] = pair(dl40, "sunday_disp", "mean_get_off")
        report["sunday_edge_disp_get_off"] = pair(edge, "sunday_disp", "mean_get_off")
        report["dl_forty_get_off"] = pair(dl40, "forty", "mean_get_off")
        report["sunday_edge_years_get_off"] = {
            str(int(y)): pair(g, "sunday_disp", "mean_get_off", min_n=6) for y, g in edge.groupby("draft_year")
        }
        complete = dl40.dropna(subset=["sunday_disp", "mean_get_off", "forty"]).copy()
        complete["forty"] = num(complete["forty"])
        complete["sunday_disp"] = num(complete["sunday_disp"])
        complete["mean_get_off"] = num(complete["mean_get_off"])
        complete["edge"] = complete.nfl_position.isin(EDGE).astype(int)
        complete["get_off_resid"] = np.nan
        for edge_flag, g in complete.groupby("edge"):
            if len(g) < 8:
                continue
            complete.loc[g.index, "get_off_resid"] = ols_resid(g["mean_get_off"], g[["forty"]])
        report["dl_complete_forty_n"] = int(len(complete))
        report["sunday_leftover_get_off_after_forty"] = residual_pair(
            complete, "sunday_disp", "mean_get_off", ["forty"]
        )
        report["sunday_leftover_get_off_after_forty_pos"] = residual_pair(
            complete, "sunday_disp", "mean_get_off", ["forty", "edge"]
        )
        report["sunday_leftover_years"] = {
            str(int(y)): residual_pair(g, "sunday_disp", "mean_get_off", ["forty", "edge"], min_n=10)
            for y, g in complete.groupby("draft_year")
        }
        report["sunday_leftover_names"] = leftover_names(complete.dropna(subset=["get_off_resid"]))
    return report
