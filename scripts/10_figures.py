"""Publication figures for the current working analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "outputs"
FIG = ROOT / "figures"
PROC = ROOT / "data" / "processed"
FIG.mkdir(parents=True, exist_ok=True)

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


def scatter(ax, df, x, y, title, xlabel, ylabel):
    d = df[[x, y, "display_name"]].copy()
    d[x] = pd.to_numeric(d[x], errors="coerce")
    d[y] = pd.to_numeric(d[y], errors="coerce")
    d = d.dropna(subset=[x, y])
    ax.scatter(d[x], d[y], s=38, c="#0B3D5C", alpha=0.85, linewidths=0)
    if len(d) >= 8:
        rho, _ = spearmanr(d[x], d[y])
        ax.set_title(f"{title}\nSpearman ρ = {rho:.2f}, n = {len(d)}")
    else:
        ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for _, row in pd.concat([d.nsmallest(2, x), d.nlargest(2, x)]).drop_duplicates().iterrows():
        ax.annotate(str(row["display_name"]), (row[x], row[y]), fontsize=8, xytext=(4, 4), textcoords="offset points")


def main() -> None:
    edge = pd.read_csv(OUT / "dl_burst_window_players.csv")
    edge = edge[edge["nfl_position"].isin(["DE", "OLB"]) & (edge["rush_snaps"].fillna(0) >= 40)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    scatter(
        axes[0],
        edge,
        "sunday_disp_1s",
        "mean_get_off",
        "EDGE Sunday first-second burst vs official get-off",
        "Mean displacement in first second after snap (yd)",
        "NGS mean get-off (s)",
    )
    scatter(
        axes[1],
        edge,
        "sunday_disp_1s",
        "quick_pressure_rate",
        "EDGE first-second burst vs quick pressure",
        "Mean displacement in first second after snap (yd)",
        "Quick pressure rate",
    )
    fig.tight_layout()
    fig.savefig(FIG / "edge_sunday_validation.png", dpi=180)
    plt.close(fig)

    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    wave = pd.read_csv(OUT / "five_yard_wave_events.csv")
    ol = outcomes.merge(wave[["nfl_id", "burst_1s", "burst_speed_at_start", "finish_onset_s"]], on="nfl_id", how="inner")
    ol = ol[ol["pass_block_snaps"].fillna(0) >= 80].copy()
    tackles = ol[(ol["nfl_position"] == "T") & (ol["pass_block_snaps"].fillna(0) >= 40)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    scatter(
        axes[0],
        ol,
        "burst_1s",
        "sack_rate",
        "OL wave plant-burst vs NFL sack rate (≥80 snaps)",
        "Wave drill 1-second burst from a near-stop (yd/s)",
        "Sack rate allowed",
    )
    scatter(
        axes[1],
        ol,
        "forty",
        "sack_rate",
        "OL official forty vs NFL sack rate (≥80 snaps)",
        "Official 40-yard dash (s)",
        "Sack rate allowed",
    )
    fig.tight_layout()
    fig.savefig(FIG / "ol_wave_burst.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    scatter(
        axes[0],
        tackles,
        "burst_1s",
        "sack_rate",
        "Tackle wave plant-burst vs NFL sack rate (≥80 snaps)",
        "Wave drill 1-second burst from a near-stop (yd/s)",
        "Sack rate allowed",
    )
    scatter(
        axes[1],
        tackles,
        "forty",
        "sack_rate",
        "Tackle official forty vs NFL sack rate (≥80 snaps)",
        "Official 40-yard dash (s)",
        "Sack rate allowed",
    )
    fig.tight_layout()
    fig.savefig(FIG / "tackle_wave_burst.png", dpi=180)
    plt.close(fig)

    cb_path = OUT / "cb_transition_players.csv"
    if cb_path.exists():
        cb = pd.read_csv(cb_path)
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
        scatter(
            axes[0],
            cb,
            "time_to_5yds",
            "coverage_epa",
            "CB 45-degree drill time-to-5 vs coverage EPA",
            "Time to 5 yd/s on 45-degree transition (s)",
            "Mean EPA on coverage pass snaps",
        )
        scatter(
            axes[1],
            cb,
            "forty",
            "coverage_epa",
            "CB official forty vs coverage EPA",
            "Official 40-yard dash (s)",
            "Mean EPA on coverage pass snaps",
        )
        fig.tight_layout()
        fig.savefig(FIG / "cb_transition_epa.png", dpi=180)
        plt.close(fig)
    print("wrote figures")


if __name__ == "__main__":
    main()
