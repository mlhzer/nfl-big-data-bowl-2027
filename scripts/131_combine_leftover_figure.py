"""Figure: Sunday leftover get-off vs locked Combine DL clocks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "outputs"
FIG = ROOT / "figures"
EDGE = {"DE", "OLB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def main() -> None:
    report = json.loads((OUT / "combine_leftover_translation_report.json").read_text(encoding="utf-8"))
    board = pd.read_csv(OUT / "dl_burst_window_players.csv")
    for col in ["rush_snaps", "sunday_disp_1s", "mean_get_off", "forty", "PASS_RUSH_DRILL__time_to_5yds", "RUN_THE_HOOP_DRILL__time_to_5yds"]:
        board[col] = num(board[col])
    complete = board[(board.combine_position == "DL") & (board.rush_snaps >= 40)].dropna(
        subset=["sunday_disp_1s", "mean_get_off", "forty"]
    ).copy()
    complete["edge"] = complete.nfl_position.isin(EDGE).astype(int)
    X = sm.add_constant(complete[["forty", "edge"]], has_constant="add")
    complete["get_off_resid"] = sm.OLS(complete["mean_get_off"], X).fit().resid
    complete["disp_resid"] = sm.OLS(complete["sunday_disp_1s"], X).fit().resid

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.titlesize": 12,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), sharey=True)
    panels = [
        (axes[0], complete, "disp_resid", report["sunday_leftover_get_off"], "Sunday residual displacement"),
        (
            axes[1],
            complete.dropna(subset=["PASS_RUSH_DRILL__time_to_5yds"]),
            "PASS_RUSH_DRILL__time_to_5yds",
            report["clocks"]["pass_rush_t5"]["leftover_get_off"],
            "Combine pass-rush time-to-5",
        ),
        (
            axes[2],
            complete.dropna(subset=["RUN_THE_HOOP_DRILL__time_to_5yds"]),
            "RUN_THE_HOOP_DRILL__time_to_5yds",
            report["clocks"]["hoop_t5"]["leftover_get_off"],
            "Combine hoop time-to-5",
        ),
    ]
    colors = {1: "#0B3D5C", 0: "#C45C26"}
    for ax, df, x, rec, title in panels:
        for edge_flag, label in ((1, "EDGE"), (0, "INTERIOR")):
            g = df[df.edge == edge_flag]
            ax.scatter(
                g[x],
                g.get_off_resid,
                s=36,
                c=colors[edge_flag],
                alpha=0.85,
                linewidths=0,
                label=label if ax is axes[0] else None,
            )
        ax.axhline(0, color="0.7", lw=0.8)
        rho = rec["rho"]
        n = rec["n"]
        ax.set_title(f"{title}\nρ = {rho:.2f}, n = {n}")
        if x == "disp_resid":
            ax.set_xlabel("Sunday residual displacement (yd)")
        else:
            ax.set_xlabel(f"{title} (s)")
        if "hoop" in title:
            incoom = df[df.display_name.eq("Thomas Incoom")]
            if len(incoom):
                row = incoom.iloc[0]
                ax.annotate(
                    "Thomas Incoom",
                    (row[x], row.get_off_resid),
                    fontsize=8,
                    xytext=(6, 6),
                    textcoords="offset points",
                )
    axes[0].set_ylabel("Get-off residual after forty and position (s)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Sunday tracking recovers residual get-off; locked Combine clocks do not", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "combine_leftover_get_off.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / "combine_leftover_get_off.png")


if __name__ == "__main__":
    main()
