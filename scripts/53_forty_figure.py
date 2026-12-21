"""Tracking reconstruction of the official forty."""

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
    step[0] = 0
    dist = np.cumsum(step)
    for i in range(1, len(dist)):
        if dist[i] >= 40.0:
            prev = dist[i - 1]
            frac = 0.0 if dist[i] == prev else (40.0 - prev) / (dist[i] - prev)
            return float((i - 1 + frac) * 0.1)
    return np.nan


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[(tracking.entity_type == "PLAYER") & (tracking.drill_name == "FORTY_YARD_DASH")]
    events = []
    for _, g in tracking.groupby("event_id"):
        events.append({"nfl_id": int(g.nfl_id.iloc[0]), "draft_year": int(g.draft_year.iloc[0]), "track_forty": forty_time(g)})
    player = pd.DataFrame(events).groupby(["nfl_id", "draft_year"]).track_forty.mean().reset_index()
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    board = player.merge(combine[["nfl_id", "forty"]], on="nfl_id").dropna(subset=["track_forty", "forty"])
    rho, _ = spearmanr(board.track_forty, board.forty)

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for year, g in board.groupby("draft_year"):
        ax.scatter(g.forty, g.track_forty, s=28, alpha=0.8, label=str(int(year)))
    lims = [
        min(board.forty.min(), board.track_forty.min()) - 0.05,
        max(board.forty.max(), board.track_forty.max()) + 0.05,
    ]
    ax.plot(lims, lims, color="#888888", linewidth=1, linestyle="--")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Official forty (s)")
    ax.set_ylabel("Onset-aligned tracking time to 40 yd (s)")
    ax.set_title(f"Tracking reconstructs the official forty\nSpearman ρ = {rho:.2f}, n = {len(board)}")
    ax.legend(frameon=False, title="Draft class")
    fig.tight_layout()
    fig.savefig(FIG / "forty_tracking_reconstruction.png", dpi=300)
    plt.close(fig)
    print("wrote", FIG / "forty_tracking_reconstruction.png", "n", len(board), "rho", round(float(rho), 3))


if __name__ == "__main__":
    main()
