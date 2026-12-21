"""Sunday DL get-off that the official forty does not already explain.

Locked board is Combine DL with at least 40 regular-season rush snaps.
The primary stays first-second displacement vs get-off. Named leftovers
are ranked inside EDGE and interior, because forty and get-off both
shift between those groups.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "outputs"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
EDGE = {"DE", "OLB"}


def num(s):
    return pd.to_numeric(s, errors="coerce")


def pair(df, a, b, min_n=8):
    d = df[[a, b]].apply(num).dropna()
    if len(d) < min_n or d[a].nunique() < 3 or d[b].nunique() < 3:
        return {"n": int(len(d)), "rho": None, "p": None}
    rho, p = spearmanr(d[a], d[b])
    return {"n": int(len(d)), "rho": float(rho), "p": float(p)}


def residual_pair(df, feat, y, controls, min_n=15):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < min_n:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def named_rows(df, cols, n=4):
    keep = ["display_name", "draft_year", "nfl_position"] + cols
    out = df[keep].copy()
    for col in cols:
        out[col] = num(out[col]).round(3)
    out["draft_year"] = out["draft_year"].astype(int)
    return out.head(n).to_dict(orient="records")


def group_leftovers(g: pd.DataFrame) -> dict:
    g = g.copy()
    med = float(g.forty.median())
    X = sm.add_constant(g[["forty"]], has_constant="add")
    g["get_off_resid"] = sm.OLS(g["mean_get_off"], X).fit().resid
    hidden = g[(g.forty > med) & (g.get_off_resid < 0)].sort_values("get_off_resid")
    bust = g[(g.forty < med) & (g.get_off_resid > 0)].sort_values("get_off_resid", ascending=False)
    return {
        "n": int(len(g)),
        "forty_median": med,
        "forty_get_off": pair(g, "forty", "mean_get_off"),
        "disp_get_off": pair(g, "sunday_disp_1s", "mean_get_off"),
        "n_hidden": int(len(hidden)),
        "n_bust": int(len(bust)),
        "hidden_get_off_slow_forty": named_rows(
            hidden, ["forty", "mean_get_off", "get_off_resid", "sunday_disp_1s", "pressure_rate_def"]
        ),
        "fast_forty_slow_get_off": named_rows(
            bust, ["forty", "mean_get_off", "get_off_resid", "sunday_disp_1s", "pressure_rate_def"]
        ),
    }


def main() -> None:
    board = pd.read_csv(OUT / "dl_burst_window_players.csv")
    for col in [
        "rush_snaps",
        "sunday_disp_1s",
        "mean_get_off",
        "forty",
        "pressure_rate_def",
        "PASS_RUSH_DRILL__time_to_5yds",
        "RUN_THE_HOOP_DRILL__time_to_5yds",
    ]:
        board[col] = num(board[col])
    dl40 = board[(board.combine_position == "DL") & (board.rush_snaps >= 40)].copy()
    complete = dl40.dropna(subset=["sunday_disp_1s", "mean_get_off", "forty"]).copy()
    complete["edge"] = complete.nfl_position.isin(EDGE).astype(int)

    X = sm.add_constant(complete[["forty"]], has_constant="add")
    complete["get_off_resid"] = sm.OLS(complete["mean_get_off"], X).fit().resid
    complete["disp_resid"] = sm.OLS(complete["sunday_disp_1s"], X).fit().resid
    Xp = sm.add_constant(complete[["forty", "edge"]], has_constant="add")
    complete["get_off_resid_pos"] = sm.OLS(complete["mean_get_off"], Xp).fit().resid
    complete["disp_resid_pos"] = sm.OLS(complete["sunday_disp_1s"], Xp).fit().resid

    report = {
        "n_dl40": int(len(dl40)),
        "n_complete_forty": int(len(complete)),
        "raw_disp_get_off": pair(dl40, "sunday_disp_1s", "mean_get_off"),
        "forty_get_off": pair(complete, "forty", "mean_get_off"),
        "disp_forty": pair(complete, "sunday_disp_1s", "forty"),
        "disp_get_off_after_forty": residual_pair(complete, "sunday_disp_1s", "mean_get_off", ["forty"]),
        "disp_get_off_after_forty_pos": residual_pair(
            complete, "sunday_disp_1s", "mean_get_off", ["forty", "edge"]
        ),
        "pass_rush_t5_get_off_resid": pair(complete, "PASS_RUSH_DRILL__time_to_5yds", "get_off_resid"),
        "hoop_t5_get_off_resid": pair(complete, "RUN_THE_HOOP_DRILL__time_to_5yds", "get_off_resid"),
        "pass_rush_t5_get_off_resid_pos": pair(
            complete, "PASS_RUSH_DRILL__time_to_5yds", "get_off_resid_pos"
        ),
        "hoop_t5_get_off_resid_pos": pair(complete, "RUN_THE_HOOP_DRILL__time_to_5yds", "get_off_resid_pos"),
        "years": {},
        "EDGE": group_leftovers(complete[complete.edge == 1]),
        "INTERIOR": group_leftovers(complete[complete.edge == 0]),
    }
    for year, g in complete.groupby("draft_year"):
        report["years"][str(int(year))] = {
            "n": int(len(g)),
            "disp_get_off_after_forty": residual_pair(
                g, "sunday_disp_1s", "mean_get_off", ["forty"], min_n=10
            ),
            "disp_get_off_after_forty_pos": residual_pair(
                g, "sunday_disp_1s", "mean_get_off", ["forty", "edge"], min_n=10
            ),
        }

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
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    rho = report["disp_get_off_after_forty_pos"]["rho"]
    n = report["disp_get_off_after_forty_pos"]["n"]
    colors = {"EDGE": "#0B3D5C", "INTERIOR": "#C45C26"}
    for label, mask in (("EDGE", complete.edge == 1), ("INTERIOR", complete.edge == 0)):
        g = complete[mask]
        axes[0].scatter(
            g.disp_resid_pos,
            g.get_off_resid_pos,
            s=42,
            c=colors[label],
            alpha=0.88,
            linewidths=0,
            label=label,
        )
    axes[0].axhline(0, color="0.7", lw=0.8)
    axes[0].axvline(0, color="0.7", lw=0.8)
    axes[0].set_title(f"Sunday tracking still ranks residual get-off\nSpearman ρ = {rho:.2f}, n = {n}")
    axes[0].set_xlabel("Displacement residual after forty and position (yd)")
    axes[0].set_ylabel("Get-off residual after forty and position (s)")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].set_xlim(float(complete.disp_resid_pos.min()) - 0.04, float(complete.disp_resid_pos.max()) + 0.10)
    named_left = {
        "Isaiah McGuire": "McGuire",
        "Tyrus Wheat": "Wheat",
        "Zeek Biggers": "Biggers",
        "Byron Murphy": "Murphy",
    }
    offsets = {
        "Isaiah McGuire": (-58, -14),
        "Tyrus Wheat": (6, 8),
        "Zeek Biggers": (8, -16),
        "Byron Murphy": (8, 8),
    }
    for _, row in complete[complete.display_name.isin(named_left)].iterrows():
        name = str(row.display_name)
        axes[0].annotate(
            named_left[name],
            (row.disp_resid_pos, row.get_off_resid_pos),
            fontsize=8,
            xytext=offsets.get(name, (4, 4)),
            textcoords="offset points",
        )

    for label, mask in (("EDGE", complete.edge == 1), ("INTERIOR", complete.edge == 0)):
        g = complete[mask]
        axes[1].scatter(
            g.forty,
            g.get_off_resid,
            s=42,
            c=colors[label],
            alpha=0.88,
            linewidths=0,
            label=label,
        )
    axes[1].axhline(0, color="0.7", lw=0.8)
    axes[1].set_title("Get-off residuals, ranked inside position")
    axes[1].set_xlabel("Official forty (s)")
    axes[1].set_ylabel("Get-off residual after forty (s)")
    axes[1].legend(frameon=False, loc="upper right")
    named = []
    for group in ("EDGE", "INTERIOR"):
        named.extend(report[group]["hidden_get_off_slow_forty"][:1])
        named.extend(report[group]["fast_forty_slow_get_off"][:1])
    last = {
        "Isaiah McGuire": "McGuire",
        "Tyrus Wheat": "Wheat",
        "Zeek Biggers": "Biggers",
        "Byron Murphy": "Murphy",
    }
    right_offsets = {
        "Isaiah McGuire": (6, -12),
        "Tyrus Wheat": (6, 8),
        "Zeek Biggers": (6, -12),
        "Byron Murphy": (6, 8),
    }
    names = {row["display_name"] for row in named}
    for _, row in complete[complete.display_name.isin(names)].iterrows():
        name = str(row.display_name)
        axes[1].annotate(
            last.get(name, name),
            (row.forty, row.get_off_resid),
            fontsize=8,
            xytext=right_offsets.get(name, (4, 4)),
            textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(FIG / "sunday_dl_forty_residual.png", dpi=300)
    plt.close(fig)

    (OUT / "sunday_dl_forty_residual_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
