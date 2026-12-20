"""Publication figures for the EDGE first-step analysis."""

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
    df = pd.read_csv(OUT / "dl_onset_players.csv")
    edge = df[df["nfl_position"].isin(["DE", "OLB"]) & (df["rush_snaps"].fillna(0) >= 40)].copy()

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.2))
    scatter(
        axes[0, 0],
        edge,
        "sunday_disp_1s",
        "mean_get_off",
        "EDGE Sunday first-second burst vs official get-off",
        "Mean displacement in first second after snap (yd)",
        "NGS mean get-off (s)",
    )
    scatter(
        axes[0, 1],
        edge,
        "RUN_THE_HOOP_DRILL__onset_time_to_5",
        "mean_get_off",
        "EDGE Combine hoop time-to-speed vs Sunday get-off",
        "Hoop drill time to 5 yd/s (s)",
        "NGS mean get-off (s)",
    )
    scatter(
        axes[1, 0],
        edge,
        "sunday_disp_1s",
        "quick_pressure_rate",
        "EDGE first-second burst vs quick pressure",
        "Mean displacement in first second after snap (yd)",
        "Quick pressure rate",
    )
    scatter(
        axes[1, 1],
        edge,
        "forty",
        "mean_get_off",
        "EDGE official forty vs Sunday get-off",
        "Official 40-yard dash (s)",
        "NGS mean get-off (s)",
    )
    fig.tight_layout()
    fig.savefig(FIG / "edge_first_step_panel.png", dpi=180)
    plt.close(fig)
    print("wrote", FIG / "edge_first_step_panel.png")


if __name__ == "__main__":
    main()
