"""Judge figure: Combine speed traces show which movement each clock actually measures."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

TRACK = ROOT / "data" / "processed" / "combine_tracking.parquet"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DRILLS = [
    (
        "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE",
        "OL five-yard wave",
        "Plant-and-go, then a late finish sprint",
        "#0B3D5C",
    ),
    (
        "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION",
        "CB 45-degree reaction",
        "Time-to-5 arrives on the stem, before the break",
        "#1F6F4A",
    ),
    (
        "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL",
        "CB 90-degree break",
        "Time-to-5 arrives after the corner leaves the stem",
        "#8A3B12",
    ),
    (
        "RUN_THE_HOOP_DRILL",
        "DL hoop drill",
        "Setup first; the 5 yd/s clock is a late finish",
        "#5B2C6F",
    ),
]


def load() -> pd.DataFrame:
    cols = ["event_id", "nfl_id", "entity_type", "time", "drill_name", "attempt", "s", "x", "y"]
    t = pd.read_parquet(TRACK, columns=cols)
    t = t[t.entity_type == "PLAYER"].copy()
    t["time"] = pd.to_datetime(t["time"], errors="coerce")
    return t.dropna(subset=["time", "s"])


def typical_event(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for event_id, ev in g.groupby("event_id"):
        ev = ev.sort_values("time")
        if len(ev) < 20:
            continue
        duration = (ev.time.iloc[-1] - ev.time.iloc[0]).total_seconds()
        t5 = np.where(ev.s.to_numpy(float) >= 5.0)[0]
        rows.append(
            {
                "event_id": event_id,
                "duration": duration,
                "t5": float(t5[0] * 0.1) if t5.size else np.nan,
                "n": int(len(ev)),
            }
        )
    meta = pd.DataFrame(rows).dropna(subset=["t5"])
    if meta.empty:
        raise RuntimeError("no typical event")
    target_dur = float(meta.duration.median())
    target_t5 = float(meta.t5.median())
    meta["score"] = (meta.duration - target_dur).abs() / max(target_dur, 0.1) + (
        meta.t5 - target_t5
    ).abs() / max(target_t5, 0.1)
    event_id = meta.sort_values("score").iloc[0].event_id
    return g[g.event_id == event_id].sort_values("time")


def main() -> None:
    tracking = load()
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), sharey=True)
    for ax, (drill, title, subtitle, color) in zip(axes.ravel(), DRILLS):
        ev = typical_event(tracking[tracking.drill_name == drill])
        t = (ev.time - ev.time.iloc[0]).dt.total_seconds().to_numpy()
        s = ev.s.to_numpy(float)
        ax.plot(t, s, color=color, lw=2.0)
        ax.axhline(5.0, color="0.55", lw=0.8, ls="--")
        hit = np.where(s >= 5.0)[0]
        if hit.size:
            ax.axvline(t[hit[0]], color=color, lw=0.9, alpha=0.55)
            ax.scatter([t[hit[0]]], [s[hit[0]]], s=28, color=color, zorder=3)
            ax.text(
                t[hit[0]] + 0.12,
                5.25,
                f"5 yd/s at {t[hit[0]]:.1f}s",
                fontsize=8,
                color=color,
            )
        if len(t) and t[-1] >= 2:
            ax.axvspan(max(t[-1] - 2.0, 0), t[-1], color="0.92", zorder=0, label="Last 2 seconds")
            if ax is axes.ravel()[0]:
                ax.legend(frameon=False, loc="upper left")
        ax.set_title(f"{title}\n{subtitle}")
        ax.set_xlabel("Seconds from clip start")
        ax.set_ylabel("Speed (yd/s)")
        ax.set_ylim(0, 10.5)
    fig.suptitle(
        "Match the clock to the drill: speed traces from typical Combine clips",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout()
    out = FIG / "drill_task_traces.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
