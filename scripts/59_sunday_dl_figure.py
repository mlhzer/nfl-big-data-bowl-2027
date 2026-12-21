"""Sunday DL first-second displacement versus get-off and pressure."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DL_POS = {"EDGE", "INTERIOR_LINE", "OLB", "MLB", "DL"}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
    }
)


def main() -> None:
    plays = pd.read_parquet(PROC / "player_play.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    kin = pd.read_parquet(OUT / "game_play_kinematics.parquet")
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    plays = plays.merge(games[["game_id", "season_type"]], on="game_id")
    rush = plays[
        (plays.season_type == "REG")
        & plays.player_get_off.notna()
        & plays.lined_up_position.astype(str).isin(DL_POS)
    ]
    sunday = (
        kin.merge(rush[["game_id", "play_id", "nfl_id"]], on=["game_id", "play_id", "nfl_id"])
        .groupby("nfl_id")
        .disp_1s.mean()
        .rename("sunday_disp")
        .reset_index()
    )
    board = outcomes[(outcomes.combine_position == "DL") & (outcomes.rush_snaps.fillna(0) >= 40)].merge(sunday, on="nfl_id")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    for ax, y, ylabel, title in [
        (axes[0], "mean_get_off", "Mean official get-off (s)", "Sunday DL first-second displacement vs get-off"),
        (axes[1], "pressure_rate_def", "Pressure rate", "Sunday DL first-second displacement vs pressure"),
    ]:
        use = board[["sunday_disp", y, "draft_year"]].dropna()
        rho, _ = spearmanr(use.sunday_disp, use[y])
        for year, g in use.groupby("draft_year"):
            ax.scatter(g.sunday_disp, g[y], s=36, alpha=0.85, label=str(int(year)))
        ax.set_xlabel("Sunday first-second displacement (yd)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\nSpearman ρ = {rho:.2f}, n = {len(use)}")
        ax.legend(frameon=False, title="Draft class")
    fig.tight_layout()
    fig.savefig(FIG / "sunday_dl_first_second.png", dpi=300)
    plt.close(fig)
    print("wrote", FIG / "sunday_dl_first_second.png", "n", len(board))


if __name__ == "__main__":
    main()
