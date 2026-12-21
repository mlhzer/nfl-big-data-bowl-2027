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
    (axes[1], report.get('cb_years_t90_epa', {}), 'CB 90-degree time-to-5 vs EPA'),
    (axes[2], report.get('sunday_residual_years', {}), 'Sunday residual get-off after forty and position'),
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
print('CB 45-degree time-to-5 vs EPA:', report.get('cb_t45_epa'))
print('CB LINE time-to-5 vs EPA:', report.get('cb_line_epa'))
print('Residual get-off bootstrap:', report.get('sunday_residual_get_off_bootstrap'))
print('Pass-rush t5 vs residual get-off:', report.get('pass_rush_t5_vs_get_off_resid_pos'))
print('Hoop t5 vs residual get-off:', report.get('hoop_t5_vs_get_off_resid_pos'))
'''
    nb = {
        "cells": [
            md(
                """# Match the Clock to the Drill: Residual DL Get-Off After Forty

Public notebook for the NFL Big Data Bowl 2027 writeup.

Competition data must be attached from Kaggle; this repo does not redistribute the CSVs.

This notebook recomputes the quoted headline checks from Combine tracking and regular-season outcomes. A clock is taken from the drill before the outcome link. Year, detector, leave-one-player, position, and football-sense checks decide whether a pooled hit becomes a ranking.

Deadline: 6 January 2027, 23:59 UTC."""
            ),
            md(
                """## Data rules used throughout

- Combine `dis` is metres; game `dis` is yards. Path length is rebuilt from `x`/`y`.
- Combine and game `a` are unsigned. Braking comes from signed speed change.
- `dir` is masked below about 1.5 yd/s.
- Outcomes use regular-season snaps only (`season_type == REG`).
- Quick pressure is the official `quick_pressure` flag."""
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

Onset-aligned tracking time to 40 yards reconstructs the official forty. A reconstructed forty is still the official stopwatch, not a new trait. The printed JSON counts forty clips that end before 40 yards after onset. Short-shuttle tracking does not cover the official 20-yard path: the JSON prints median x-span, median onset-aligned path, and the count of events that reach 20 yards."""
            ),
            md(
                """## Sunday DL get-off is the usable board

Sunday first-second displacement ranks EDGE and DL get-off in every draft class. Get-off is itself a first-movement clock, so that link is partly a measurement check. Quick pressure is the official `quick_pressure` flag. After forty, Sunday displacement still ranks DL get-off. The printed JSON recomputes residual get-off after forty and EDGE/interior, the player bootstrap interval, leave-one-player range, year splits, residual pressure, and the named residuals inside position. Locked Combine DL clocks are scored against get-off residual after forty and EDGE/interior. Pass-rush time-to-5 is near zero, body-control displacement is near zero, and hoop time-to-5 is year-unstable. Named residuals are a get-off board, not a pressure ranking. 2025 residual pressure fails."""
            ),
            md(
                """## Combine clocks on the holdout board

The holdout board is the product that stops a stem sprint, a late finish, or a reconstructed forty from becoming a ranking.

OL wave `burst_1s` keeps a negative sack sign in every class and is nearly independent of forty. Residual burst vs sack after forty, weight, and draft is printed on the ≥40 snap board. The 2025 holdout does not clear p=0.05.

CB 90-degree time-to-5 is delayed break timing and is the clock in the middle panel below. CB 45-degree time-to-5 is straight-stem acceleration; the JSON prints the career link, the 2023 miss, and the 2024 class season split. LINE time-to-5 is the same stem-acceleration family.

The official forty already ranks DL get-off. OL forty vs sack is weaker. CB forty does not rank coverage EPA."""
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
