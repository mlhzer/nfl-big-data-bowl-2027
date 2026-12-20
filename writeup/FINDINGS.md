# Verified findings so far

These numbers come from local scripts. They are working results, not a finished submission.

## Competition reality

This is a judged writeup contest. There is no live numeric leaderboard to climb. Deadline: 6 January 2027, 23:59 UTC.

## Data checks

- 510 prospects, 2023–2025.
- Combine `dis` is metres; game `dis` is yards.
- Acceleration is unsigned. Braking must be derived from speed.
- Official forty is missing for 86 players, including 24 DL.

## What failed a robustness check

Pooled DL correlations mixed edge rushers with interior linemen. Pass-rush acceleration vs quick pressure looked useful in the pool and collapsed inside EDGE and INTERIOR separately. That pooled result is not used as a headline claim.

Hoop-drill clock time from the first frame includes setup. It is not a pure first-step stopwatch. One EDGE trace (Thomas Incoom) reaches 5 yd/s far earlier than the rest of the drill distribution and must be audited before the writeup figure is frozen.

## What currently survives within EDGE (DE/OLB, ≥40 regular-season rush snaps, n≈44–48)

- Sunday first-second displacement vs official get-off: ρ ≈ −0.84
- Sunday time to 4 yd/s vs official get-off: ρ ≈ 0.63
- Combine hoop time to 5 yd/s vs get-off: ρ ≈ 0.47
- Official forty vs get-off: ρ ≈ 0.48
- Sunday first-second displacement vs quick pressure: ρ ≈ 0.48
- Adding hoop time to a forty + weight + draft get-off model: R² 0.425 → 0.502, hoop p ≈ 0.043, n = 34

## Next work

1. Build a burst-window hoop/pass-rush feature that ignores setup.
2. Repeat EDGE models with snap-weighted outcomes and a 2025 holdout.
3. Only then freeze the writeup metric and public notebook.
