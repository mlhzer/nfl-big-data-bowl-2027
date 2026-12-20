"""Short-zone Combine displacement versus Sunday get-off and pressure."""

from __future__ import annotations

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
        gather = np.where(s < 1.0)[0]
        g0 = int(gather[0]) if gather.size else 0
        hit = np.where(s[g0:] >= 1.0)[0]
        onset = g0 + int(hit[0]) if hit.size else g0
        end = min(onset + 10, len(s) - 1)
        recs.append(
            {
                "nfl_id": int(d.nfl_id.iloc[0]),
                "disp_1s": float(np.hypot(x[end] - x[onset], y[end] - y[onset])) if end > onset else np.nan,
            }
        )
    player = pd.DataFrame(recs).groupby("nfl_id").disp_1s.mean().reset_index()
    outcomes = pd.read_parquet(OUT / "player_outcomes.parquet")
    board = outcomes.merge(player, on="nfl_id")
    board = board[(board.combine_position == "DL") & (board.rush_snaps.fillna(0) >= 40)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    for ax, y, ylabel, title in [
        (axes[0], "mean_get_off", "Mean official get-off (s)", "Gather-aligned short-zone displacement vs get-off"),
        (axes[1], "pressure_rate_def", "Pressure rate", "Gather-aligned short-zone displacement vs pressure"),
    ]:
        use = board[["disp_1s", y, "draft_year"]].dropna()
        rho, _ = spearmanr(use["disp_1s"], use[y])
        for year, g in use.groupby("draft_year"):
            ax.scatter(g["disp_1s"], g[y], s=36, alpha=0.85, label=str(int(year)))
        ax.set_xlabel("Combine first-second displacement (yd)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\nSpearman ρ = {rho:.2f}, n = {len(use)}")
        ax.legend(frameon=False, title="Draft class", loc="upper left" if y == "pressure_rate_def" else "upper right")
    fig.tight_layout()
    fig.savefig(FIG / "dl_short_zone.png", dpi=180)
    plt.close(fig)
    print("wrote", FIG / "dl_short_zone.png")


if __name__ == "__main__":
    main()
