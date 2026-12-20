"""Write the Kaggle writeup card at 1120x560 so the 2:1 cover and 1:1 crop stay readable."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "figures" / "writeup_card.png"
SRC = ROOT / "figures" / "sunday_dl_forty_residual.png"


def crop_left_panel(path: Path) -> Image.Image:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    return im.crop((int(w * 0.02), int(h * 0.12), int(w * 0.50), int(h * 0.96)))


def main() -> None:
    fig = plt.figure(figsize=(11.2, 5.6), dpi=100, facecolor="#081522")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1120)
    ax.set_ylim(0, 560)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            1120,
            560,
            boxstyle="square,pad=0",
            facecolor="#081522",
            edgecolor="none",
        )
    )
    ax.add_patch(plt.Rectangle((0, 548), 1120, 12, color="#C8102E", lw=0))
    ax.add_patch(plt.Rectangle((0, 0), 1120, 8, color="#C8102E", lw=0))

    if SRC.exists():
        panel = crop_left_panel(SRC)
        inset = fig.add_axes([0.055, 0.14, 0.32, 0.70])
        inset.imshow(panel)
        inset.axis("off")
        inset.set_facecolor("#081522")

    ax.text(
        430,
        392,
        "MATCH THE CLOCK",
        color="#F4F7FA",
        fontsize=28,
        fontweight="bold",
        fontname="DejaVu Sans",
        va="center",
    )
    ax.text(
        430,
        334,
        "TO THE DRILL",
        color="#F4F7FA",
        fontsize=28,
        fontweight="bold",
        fontname="DejaVu Sans",
        va="center",
    )
    ax.text(
        430,
        268,
        "Sunday tracking still ranks leftover get-off\nafter the official forty.",
        color="#C5D6E4",
        fontsize=13,
        va="center",
        linespacing=1.35,
    )
    ax.text(
        430,
        168,
        "NFL Big Data Bowl 2027   ·   Open Track",
        color="#8FB4CC",
        fontsize=11,
        va="center",
    )
    ax.text(
        430,
        118,
        "Spearman ρ ≈ −0.84    n = 69",
        color="#F2C14E",
        fontsize=13,
        fontweight="bold",
        va="center",
    )

    fig.savefig(OUT, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(OUT)
    print(f"wrote {OUT} {im.size} {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
