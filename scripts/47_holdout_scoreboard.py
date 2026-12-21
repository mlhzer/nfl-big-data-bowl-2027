"""Holdout scoreboard for Combine clocks and draft-class checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "outputs"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10,
        "axes.titlesize": 12,
    }
)


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def cell(rec):
    if not rec or rec.get("rho") is None:
        return np.nan, ""
    return float(rec["rho"]), f"{rec['rho']:.2f}\nn={rec['n']}"


def main() -> None:
    wave_years = load("wave_phase_report.json")["year_links"]["ol40_burst_sack"]
    wave_pool = load("ol_season_split_report.json")["pooled_unweighted_sack"]
    mirror = load("pass_pro_mirror_report.json")
    cb45 = load("cb_transition_report.json")
    cb90 = load("cb_90_degree_report.json")
    body = load("dl_remaining_holdout_report.json")["BODY_CONTROL_DRILL"]
    pull = load("body_control_long_pull_report.json")["long_pull"]

    rows = [
        (
            "OL wave burst vs sack",
            wave_pool,
            wave_years["2023"],
            wave_years["2024"],
            wave_years["2025"],
        ),
        (
            "Pass-pro time-to-2 vs sack",
            mirror["links"]["time_to_2"]["sack"],
            mirror["years"]["time_to_2"]["2023"]["sack"],
            mirror["years"]["time_to_2"]["2024"]["sack"],
            mirror["years"]["time_to_2"]["2025"]["sack"],
        ),
        (
            "CB 45-degree time-to-5 vs EPA",
            cb45["links"]["t5_epa"],
            cb45["years"]["2023"]["epa"],
            cb45["years"]["2024"]["epa"],
            cb45["years"]["2025"]["epa"],
        ),
        (
            "CB 90-degree time-to-5 vs EPA",
            cb90["career"]["t5_epa"],
            cb90["years"]["2023"]["t5_epa"],
            cb90["years"]["2024"]["t5_epa"],
            cb90["years"]["2025"]["t5_epa"],
        ),
        (
            "DL body-control disp vs pressure",
            body["disp_pressure"],
            body["years"]["2023"]["disp_pressure"],
            body["years"]["2024"]["disp_pressure"],
            body["years"]["2025"]["disp_pressure"],
        ),
        (
            "OL long-pull time-to-5 vs pressure",
            pull["t5_pressure"],
            pull["years_pressure"]["2023"],
            pull["years_pressure"]["2024"],
            pull["years_pressure"]["2025"],
        ),
    ]

    labels = [r[0] for r in rows]
    cols = ["Pooled", "2023", "2024", "2025"]
    mat = np.full((len(rows), 4), np.nan)
    annot = [[""] * 4 for _ in rows]
    for i, row in enumerate(rows):
        for j, rec in enumerate(row[1:]):
            mat[i, j], annot[i][j] = cell(rec)

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.75, vmax=0.75, aspect="auto")
    ax.set_xticks(range(4), cols)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("Combine clocks: pooled links and draft-class holdouts")
    for i in range(len(rows)):
        for j in range(4):
            shade = "white" if np.isfinite(mat[i, j]) and abs(mat[i, j]) >= 0.45 else "black"
            ax.text(j, i, annot[i][j], ha="center", va="center", color=shade, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman ρ")
    fig.tight_layout()
    fig.savefig(FIG / "holdout_scoreboard.png", dpi=300)
    plt.close(fig)
    print("wrote", FIG / "holdout_scoreboard.png")


if __name__ == "__main__":
    main()
