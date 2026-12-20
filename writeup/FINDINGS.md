# Verified findings so far

These numbers come from local scripts. They are working results, not a finished submission.

## Competition reality

This is a judged writeup contest. There is no live numeric leaderboard to climb. Deadline: 6 January 2027, 23:59 UTC.

## Data checks

- 510 prospects, 2023–2025.
- Combine `dis` is metres; game `dis` is yards.
- Acceleration is unsigned. Braking must be derived from speed.
- Official forty is missing for 86 players, including 24 DL.

## EDGE audit

Thomas Incoom is the only DL who reaches 5 yd/s in the first 4 seconds of `RUN_THE_HOOP_DRILL`. His trace is continuous: 5.12 yd/s at 2.5 s, then he decelerates through the hoop. He is an early-speed outlier, not a teleport.

The hoop drill itself is a setup-plus-finish pattern. Median DL time to 5 yd/s is 6.8 s, near the end of a ~7.5 s clip. Time-to-5 from the first frame is a late-finish threshold, not a first-step stopwatch.

After replacing that threshold with burst-window features, Combine hoop/pass-rush measures do **not** add reliable EDGE get-off or pressure signal beyond forty, weight, and draft slot. Sunday tracking still validates cleanly inside EDGE (≥40 rush snaps, n=48):

- First-second displacement vs official get-off: ρ ≈ −0.84
- First-second displacement vs quick pressure: ρ ≈ 0.48

## Current best Combine-to-NFL lead

Offensive line `FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE` 1-second burst:

- All OL with ≥80 pass-block snaps: sack rate ρ ≈ −0.41, n=67, p≈0.0007
- Same burst vs pressure rate: ρ ≈ −0.34, p≈0.005
- Burst vs official forty: ρ ≈ 0.03 — this is not a recycled 40 time
- Adding burst to weight + draft + arm + NGS: pressure R² 0.216 → 0.271, burst p≈0.036
- Split: tackles keep the sack link (ρ ≈ −0.42, n=29, p≈0.023); guards do not (p≈0.20)
- 2025 holdout for sack rate does **not** beat the baseline. Do not freeze this metric yet.

Interior `FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION` time-to-5 vs pressure rate: ρ ≈ −0.54, n=36. This still overlaps forty (ρ ≈ 0.40) and needs an increment test.

## Next work

1. Tackle-only wave models with snap weights, position controls, and a larger holdout design.
2. Interior wave increment over forty.
3. Revisit WR/DB only after role filters.
4. Freeze the writeup only after a holdout that survives.
