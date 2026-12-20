"""Figures for OL season splits and the 2024 CB career-versus-rookie check."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DB_POS = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}
OL_POS = {"T", "G", "C", "EXTRA_OL"}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
    }
)


def num(s):
    return pd.to_numeric(s, errors="coerce")


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def ol_season():
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    plays = plays.merge(games[["game_id", "season", "season_type"]], on="game_id")
    reg = plays[plays.season_type == "REG"]
    ol = reg[reg.pressure_allowed.notna() & reg.lined_up_position.astype(str).isin(OL_POS)].copy()
    ol["pressure"] = as_bool(ol.pressure_allowed).astype(float)
    ol["sack_allowed"] = num(ol.sack_allowed)
    season = ol.groupby(["nfl_id", "season"]).agg(
        snaps=("play_id", "size"),
        sack_rate=("sack_allowed", "mean"),
        pressure_rate=("pressure", "mean"),
    ).reset_index()
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    players = pd.read_parquet(PROC / "players.parquet")
    base = wave.merge(players[["nfl_id", "display_name", "nfl_position"]], on="nfl_id")
    return season.merge(base, on="nfl_id")


def cb_season():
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
    season = cov.groupby(["nfl_id", "season"]).agg(snaps=("play_id", "size"), coverage_epa=("epa", "mean")).reset_index()
    cb = pd.read_csv(OUT / "cb_transition_players.csv")
    return season.merge(cb.drop(columns=["coverage_epa", "cov_pass_snaps"]), on="nfl_id")


def heatmap(ax, table, title):
    years = [2023, 2024, 2025]
    seasons = [2023, 2024, 2025]
    mat = np.full((3, 3), np.nan)
    labels = [[""] * 3 for _ in range(3)]
    for i, draft in enumerate(years):
        for j, seas in enumerate(seasons):
            rec = table.get(f"{draft}_{seas}")
            if rec and rec.get("rho") is not None:
                mat[i, j] = rec["rho"]
                labels[i][j] = f"{rec['rho']:.2f}\nn={rec['n']}"
            else:
                labels[i][j] = "—"
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.7, vmax=0.7)
    ax.set_xticks(range(3), [str(s) for s in seasons])
    ax.set_yticks(range(3), [str(y) for y in years])
    ax.set_xlabel("NFL season")
    ax.set_ylabel("Draft class")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=9, color="#111")
    return im


def main() -> None:
    ol_rep = json.loads((OUT / "ol_pressure_multiseason_report.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), constrained_layout=True)
    heatmap(axes[0], ol_rep["sack_by_draft_and_season"], "OL burst vs sack rate")
    im = heatmap(axes[1], ol_rep["pressure_by_draft_and_season"], "OL burst vs pressure rate")
    fig.colorbar(im, ax=axes, shrink=0.82, label="Spearman ρ")
    fig.savefig(FIG / "ol_season_split_links.png", dpi=160)
    plt.close(fig)

    cb = cb_season()
    y24 = cb[cb.draft_year == 2024]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True, constrained_layout=True)
    for ax, seas, title in [
        (axes[0], 2024, "2024 CB class, 2024 season"),
        (axes[1], 2025, "2024 CB class, 2025 season"),
    ]:
        use = y24[(y24.season == seas) & (y24.snaps >= 40)].copy()
        ax.scatter(use.time_to_5yds, use.coverage_epa, s=42, c="#0B3D5C", alpha=0.85, linewidths=0)
        rho, p = spearmanr(use.time_to_5yds, use.coverage_epa)
        ax.set_title(f"{title}\nρ={rho:.2f}, n={len(use)}")
        ax.set_xlabel("Combine time-to-5 (s)")
        ax.axhline(0, color="#999", lw=0.8)
    axes[0].set_ylabel("Coverage EPA / pass snap")
    fig.savefig(FIG / "cb_2024_season_split.png", dpi=160)
    plt.close(fig)
    print("wrote figures")


if __name__ == "__main__":
    main()
