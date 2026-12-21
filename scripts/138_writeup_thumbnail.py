"""Write a high-resolution Kaggle writeup card.

Kaggle stores the cover near 1080x540 and also uses a centered square crop.
The card is drawn at 3360x1680 so the stored downsample stays sharp.
Title, scatter, and axis labels stay inside the centered square.
The cover uses a light report background so it reads as an official entry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from matplotlib.patches import FancyBboxPatch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "figures" / "writeup_card.png"
SQUARE = ROOT / "figures" / "writeup_card_square.png"
BOARD = ROOT / "outputs" / "dl_burst_window_players.csv"
EDGE = {"DE", "OLB"}
NAMED = {
    "Isaiah McGuire": "McGuire",
    "Tyrus Wheat": "Wheat",
    "Zeek Biggers": "Biggers",
    "Byron Murphy": "Murphy",
}
OFFSETS = {
    "McGuire": (-86, 12),
    "Wheat": (14, 14),
    "Biggers": (10, -20),
    "Murphy": (12, 12),
}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def leftover_board() -> pd.DataFrame:
    board = pd.read_csv(BOARD)
    for col in ["rush_snaps", "sunday_disp_1s", "mean_get_off", "forty"]:
        board[col] = num(board[col])
    complete = board[(board.combine_position == "DL") & (board.rush_snaps >= 40)].dropna(
        subset=["sunday_disp_1s", "mean_get_off", "forty"]
    ).copy()
    complete["edge"] = complete.nfl_position.isin(EDGE).astype(int)
    design = sm.add_constant(complete[["forty", "edge"]], has_constant="add")
    complete["disp_resid_pos"] = sm.OLS(complete["sunday_disp_1s"], design).fit().resid
    complete["get_off_resid_pos"] = sm.OLS(complete["mean_get_off"], design).fit().resid
    return complete


def main() -> None:
    complete = leftover_board()
    fig = plt.figure(figsize=(16.8, 8.4), dpi=200, facecolor="#F4F1EA")
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, 3360)
    canvas.set_ylim(0, 1680)
    canvas.axis("off")
    canvas.add_patch(
        FancyBboxPatch((0, 0), 3360, 1680, boxstyle="square,pad=0", facecolor="#F4F1EA", edgecolor="none")
    )
    canvas.add_patch(plt.Rectangle((0, 1644), 3360, 36, color="#0B1F33", lw=0))
    canvas.add_patch(plt.Rectangle((0, 1608), 3360, 36, color="#C8102E", lw=0))
    canvas.add_patch(plt.Rectangle((0, 0), 3360, 28, color="#0B1F33", lw=0))

    canvas.text(1680, 1536, "MATCH THE CLOCK", color="#0B1F33", fontsize=36, fontweight="bold", ha="center", va="center")
    canvas.text(1680, 1448, "TO THE DRILL", color="#0B1F33", fontsize=36, fontweight="bold", ha="center", va="center")
    canvas.text(
        1680,
        1376,
        "Residual DL get-off after the forty",
        color="#3D4C5C",
        fontsize=22,
        ha="center",
        va="center",
    )

    panel = FancyBboxPatch(
        (900, 250),
        1560,
        1040,
        boxstyle="round,pad=0,rounding_size=18",
        facecolor="#FFFFFF",
        edgecolor="#D7D0C4",
        mutation_aspect=0.6,
        linewidth=2,
    )
    canvas.add_patch(panel)

    scatter = fig.add_axes([0.355, 0.24, 0.30, 0.48])
    scatter.set_facecolor("#FFFFFF")
    for spine in scatter.spines.values():
        spine.set_color("#D7D0C4")
    colors = {1: "#0B3D5C", 0: "#C45C26"}
    for edge_flag, label in ((1, "EDGE"), (0, "INTERIOR")):
        g = complete[complete.edge == edge_flag]
        scatter.scatter(
            g.disp_resid_pos,
            g.get_off_resid_pos,
            s=78,
            c=colors[edge_flag],
            alpha=0.94,
            linewidths=0,
            label=label,
            zorder=3,
        )
    scatter.axhline(0, color="#B7B1A6", lw=1.2, zorder=1)
    scatter.axvline(0, color="#B7B1A6", lw=1.2, zorder=1)
    scatter.set_xlim(float(complete.disp_resid_pos.min()) - 0.07, float(complete.disp_resid_pos.max()) + 0.09)
    scatter.set_ylim(float(complete.get_off_resid_pos.min()) - 0.035, float(complete.get_off_resid_pos.max()) + 0.03)
    scatter.set_xlabel("Sunday residual displacement (yd)", fontsize=16, color="#1B2430", labelpad=8)
    scatter.set_ylabel("Get-off residual (s)", fontsize=16, color="#1B2430", labelpad=10)
    scatter.tick_params(axis="both", labelsize=13, colors="#1B2430")
    scatter.legend(frameon=False, fontsize=13, loc="upper right")
    for _, row in complete[complete.display_name.isin(NAMED)].iterrows():
        label = NAMED[str(row.display_name)]
        scatter.annotate(
            label,
            (row.disp_resid_pos, row.get_off_resid_pos),
            fontsize=13,
            color="#1B2430",
            xytext=OFFSETS[label],
            textcoords="offset points",
        )

    canvas.text(
        1680,
        168,
        "Spearman ρ ≈ −0.84     n = 69     ·     Open Track",
        color="#0B1F33",
        fontsize=22,
        fontweight="bold",
        ha="center",
        va="center",
    )

    fig.savefig(OUT, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(OUT).convert("RGB")
    if im.size != (3360, 1680):
        im = im.resize((3360, 1680), Image.Resampling.LANCZOS)
    im.save(OUT, optimize=True)
    w, h = im.size
    left = (w - h) // 2
    im.crop((left, 0, left + h, h)).save(SQUARE)
    print(f"wrote {OUT} {im.size} {OUT.stat().st_size} bytes")
    print(f"wrote {SQUARE}")


if __name__ == "__main__":
    main()
