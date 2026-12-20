# Competitive strategy

This is a judged analytics competition. Placement is not a live prediction leaderboard.

## Thesis

The stopwatch records that a drill happened. Tracking records *how*. The useful signal is not a generic “Combine athleticism” residual. It is **drill-task matching**:

- Sunday EDGE tracking is a validated get-off and pressure measure; Combine EDGE features still need a holdout that survives
- Do not treat hoop-drill time-to-5 as a first-step measure; that drill finishes with a late burst
- OL wave `burst_1s` is a plant-and-go from a near-stop, not finish speed; it is nearly independent of the forty
- Do not treat Sunday OL first-second displacement as a clean pass-set skill; more movement currently tracks distress
- WR curl throttle vs break separation is year-unstable; comeback-brake claims that depend on clip tails are withdrawn
- DB coverage links need a pre-specified family and a 2025 sign check, not a kitchen-sink screen
- CB 45-degree time-to-5 is an early backpedal/transition clock; slower arrival currently tracks better coverage EPA, and that sign still needs a football explanation

## What judges need to see

1. Explicit Combine tracking → regular-season linkage (pass/fail).
2. Increment over forty time, size, draft capital, and NGS athleticism.
3. Reliability, position filters, and 2025 holdout.
4. Named-player football sense checks.
5. A board a scout can use: hidden traits, bust risk, development cue.
6. ≤ 2,000 words, fewer than 10 figures/tables, public notebook.

## Known data rules

- Combine `dis` is metres; game `dis` is yards. Rebuild path length from `x`/`y`.
- Combine and game `a` are magnitudes. Braking comes from signed speed change.
- `dir` is noise below ~1.5 yd/s.
- Missing Combine numbers are stored as `NA` in the CSVs.
- Evaluate regular-season snaps (`season_type == REG`).

## Current empirical leads

See `outputs/drill_specific_linkages.csv` and `outputs/linkage_screen.csv`.
