"""OL wave leftover sack after the official forty.

Locked primary stays wave burst_1s vs sack rate on OL with at least 40
pass-block snaps. Leftover sack is the residual after forty. Do not freeze
if year leftovers miss.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

OUT = ROOT / "outputs"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def residual_pair(df, feat, y, controls, min_n=15):
    use = df[[feat, y] + controls].apply(num).dropna()
    if len(use) < min_n:
        return {"n": int(len(use)), "rho": None, "p": None}

    def resid(col, X):
        return sm.OLS(col, sm.add_constant(X, has_constant="add")).fit().resid

    rho, p = spearmanr(resid(use[feat], use[controls]), resid(use[y], use[controls]))
    return {"n": int(len(use)), "rho": float(rho), "p": float(p)}


def main() -> None:
    wave = pd.read_csv(OUT / "ol_wave_players.csv")
    ol40 = wave[num(wave.pass_block_snaps) >= 40].copy()
    complete = ol40.dropna(subset=["burst_1s", "sack_rate", "forty"]).copy()
    report = {
        "n_ol40": int(len(ol40)),
        "n_complete_forty": int(len(complete)),
        "sack_after_forty": residual_pair(complete, "burst_1s", "sack_rate", ["forty"]),
        "years": {
            str(int(y)): residual_pair(g, "burst_1s", "sack_rate", ["forty"], min_n=10)
            for y, g in complete.groupby("draft_year")
        },
        "tackles": residual_pair(
            complete[complete.nfl_position.eq("T")], "burst_1s", "sack_rate", ["forty"], min_n=10
        ),
        "guards": residual_pair(
            complete[complete.nfl_position.eq("G")], "burst_1s", "sack_rate", ["forty"], min_n=10
        ),
    }
    (OUT / "ol_wave_leftover_sack_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
