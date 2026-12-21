"""Rebuild the public notebook so it can run without the local src tree."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADLINE = (ROOT / "src" / "bdb2027" / "headline.py").read_text(encoding="utf-8")
NOTEBOOK = ROOT / "notebooks" / "bdb2027_public.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip("\n").split("\n")]}


def code(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    source = [line + "\n" for line in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def main() -> None:
    bootstrap = '''
from pathlib import Path
import sys
import json

HERE = Path('.').resolve()
ROOT = HERE.parent if HERE.name == 'notebooks' else HERE
candidates = [ROOT / 'src', HERE / 'src', HERE.parent / 'src', Path('/kaggle/working/src')]
src = next((p for p in candidates if (p / 'bdb2027' / 'headline.py').exists()), None)
if src is None:
    raise FileNotFoundError('bdb2027.headline is missing; rerun the write cell')
sys.path.insert(0, str(src))
from bdb2027.headline import recompute
from IPython.display import display
import matplotlib.pyplot as plt

report = recompute()
print(json.dumps(report, indent=2))
'''
    plots = '''
years = ['2023', '2024', '2025']
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
series = [
    (axes[0], report.get('ol_years_burst_sack', {}), 'OL wave burst vs sack'),
    (axes[1], report.get('cb_years_t90_epa', {}), 'CB 90 time-to-5 vs EPA'),
    (axes[2], report.get('sunday_edge_years_get_off', {}), 'Sunday EDGE disp vs get-off'),
]
for ax, data, title in series:
    vals = [data.get(y, {}).get('rho') for y in years]
    ax.axhline(0, color='0.5', lw=0.8)
    ax.bar(years, [0 if v is None else v for v in vals], color='#1f4e79')
    ax.set_ylim(-1, 1)
    ax.set_title(title)
    ax.set_ylabel('Spearman rho')
fig.tight_layout()
plt.show()
print('Year splits are the holdout, not decoration.')
'''
    nb = {
        "cells": [
            md(
                """# Match the Clock to the Drill: Residual DL Get-Off After Forty

Public notebook for the NFL Big Data Bowl 2027 writeup.

Competition data must be attached from Kaggle; this repo does not redistribute the CSVs.

This notebook recomputes the headline checks. A clock is taken from the drill before the outcome link. Year, detector, leave-one-player, position, and football-sense checks decide whether a pooled hit becomes a ranking.

Deadline: 6 January 2027, 23:59 UTC."""
            ),
            md(
                """## Data rules used throughout

- Combine `dis` is metres; game `dis` is yards. Path length is rebuilt from `x`/`y`.
- Combine and game `a` are unsigned. Braking comes from signed speed change.
- `dir` is masked below about 1.5 yd/s.
- Outcomes use regular-season snaps only (`season_type == REG`)."""
            ),
            code(
                "from pathlib import Path\n"
                "HERE = Path('.').resolve()\n"
                "ROOT = HERE.parent if HERE.name == 'notebooks' else HERE\n"
                "Path(ROOT / 'src/bdb2027').mkdir(parents=True, exist_ok=True)\n"
                "(ROOT / 'src/bdb2027/__init__.py').write_text('', encoding='utf-8')\n"
                "HEADLINE = " + repr(HEADLINE) + "\n"
                "(ROOT / 'src/bdb2027/headline.py').write_text(HEADLINE, encoding='utf-8')"
            ),
            code(bootstrap),
            md(
                """## Measurement layer

Onset-aligned tracking time to 40 yards reconstructs the official forty. A reconstructed forty is still the official stopwatch, not a new trait. Short-shuttle tracking does not cover the official 20-yard path."""
            ),
            md(
                """## Sunday DL get-off is the usable board

Sunday first-second displacement ranks EDGE and DL get-off in every draft class. Get-off is itself a first-movement clock, so that link is partly a measurement check. After forty, Sunday displacement still ranks DL get-off. The printed JSON recomputes residual get-off after forty and EDGE/interior, plus the year splits and the named residuals inside position. Leave-one-player get-off rho stays tight. Team-adjusted get-off is ρ ≈ −0.74. Opponent-adjusted get-off, rookie-season get-off, and early-down and passing-down splits keep the same sign. Named residuals are ranked inside position: Isaiah McGuire and Zeek Biggers get off faster than their forties, and Tyrus Wheat and Byron Murphy get off slower. Those residuals are a get-off board, not a pressure ranking. After team-season get-off adjustment, residual get-off after forty and position stays negative in every class, and some named residuals move. Locked Combine DL clocks do not recover that residual get-off. Pass-rush time-to-5 is near zero, and hoop time-to-5 is year-unstable. After get-off, Sunday displacement still ranks pressure in the pooled DL board. The 2025 EDGE pressure link fails. 2025 residual pressure also fails. Sunday OL displacement fails the 2025 sack check and team adjustment. Sunday WR separation fails the 2024 residual check. Sunday CB coverage EPA fails 2023."""
            ),
            md(
                """## Combine clocks on the holdout board

OL wave `burst_1s` keeps a negative sack sign in every class and is nearly independent of forty. The 2025 holdout does not clear p=0.05, and tackle/guard year signs swap.

CB 90-degree time-to-5 keeps a negative career EPA sign, including 2023. Every event reaches 5 yd/s after the stem break, so the clock is delayed break timing. Season splits still fail.

CB 45-degree time-to-5 is straight-stem acceleration. The named transition happens about 2 seconds later, and the later break clocks do not rank coverage EPA. LINE time-to-5 is the same stem-acceleration family.

Pass-pro time-to-2 waits for a later shuffle cycle in 62% of events. BODY_CONTROL and FOUR_BAG peaks are late finishes. Long-pull time-to-5 is finish acceleration after the pull turn. Short-zone first-second displacement is the opening drop from rest. 2023–2024 traces mix one-way and return paths. Interior front-start 2025 clips rarely reach 5 yd/s in the first 4 seconds. Pass-rush time-to-5 is a real rush clock and still fails EDGE, 2024, and the residual after forty. WR go, dagger, speed-out, comeback, curl, post-corner, sail, and fade time-to-5 clocks are stem acceleration. Slot-strike time-to-5 mixes stem speed and post-plant recovery by year. 2025 post-corner right stems are diagonal.

The official forty already ranks DL get-off. OL forty vs sack is weaker and 2024 reverses. CB forty does not rank coverage EPA."""
            ),
            code(plots),
            md("Sunday DL residual get-off is the scout board. Combine clocks that fail year, detector, leave-one-player, position, or football-sense checks stay off the ranking board."),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", NOTEBOOK)


if __name__ == "__main__":
    main()
