# Verified findings so far

These numbers come from local scripts. They are working results, not a finished submission.

## Competition reality

This is a judged writeup contest. There is no live numeric leaderboard to climb. Deadline: 6 January 2027, 23:59 UTC.

## Data checks

- 510 prospects, 2023–2025.
- Combine `dis` is metres; game `dis` is yards.
- Acceleration is unsigned. Braking must be derived from speed.
- Official forty is missing for 86 players, including 24 DL.
- 2025 Combine clips are not the same length as 2023–2024. Comeback routes run long after the plant; five-yard wave clips are shorter.

## EDGE audit

Thomas Incoom is the only DL who reaches 5 yd/s in the first 4 seconds of `RUN_THE_HOOP_DRILL`. His trace is continuous. The hoop drill itself is a setup-plus-finish pattern. After burst-window features, Combine EDGE measures do **not** add reliable get-off or pressure signal beyond forty, weight, and draft slot.

Sunday tracking still validates inside EDGE (≥40 rush snaps, n=48):

- First-second displacement vs official get-off: ρ ≈ −0.84
- First-second displacement vs quick pressure: ρ ≈ 0.48

## OL wave drill

`FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE` is a slide-shuffle, then a late finish sprint. Peak speed is always in the last 2 seconds. Nobody reaches 5 yd/s before 4 seconds. Median time-to-5 is 13.3 s.

The useful quantity is not finish speed. `burst_1s` starts from a near-stop (median 0.42 yd/s) and 96% of those bursts happen before the finish sprint. It is a plant-and-go during the wave.

OL with ≥80 pass-block snaps, n=67:

- Burst vs sack rate: ρ ≈ −0.41, p≈0.0007
- Burst vs pressure rate: ρ ≈ −0.34, p≈0.005
- Burst vs official forty: ρ ≈ 0.03
- Residual burst vs sack after forty + weight + draft: ρ ≈ −0.36, p≈0.008, n=54
- Adding burst to weight + draft + arm + NGS: pressure R² 0.216 → 0.271, burst p≈0.036
- Snap-weighted sack model: burst p≈0.059
- Snaps ≥200: burst vs sack ρ ≈ −0.50, n=59

Year split, OL ≥40 snaps:

- 2023 sack ρ ≈ −0.39, n=24
- 2024 sack ρ ≈ −0.44, n=27
- 2025 sack ρ ≈ −0.29, n=22, p≈0.19

Tackles ≥40 snaps, n=30: burst vs sack ρ ≈ −0.41. Guards do not clear p=0.05. The 2025 tackle feature link is ρ ≈ −0.70, n=9, but dropping one high-burst tackle removes significance. The 2025 multivariate holdout still ranks backward. Do not freeze this metric.

Sunday OL first-second displacement on pass-block snaps is a distress signal, not a clean set skill: more movement tracks higher pressure and sack rates (OL ≥80, ρ ≈ 0.34 / 0.37). Combine wave burst does not translate to that Sunday quantity.

## Interior wave

`FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION` time-to-5 is early (median 3.85 s), unlike the OL wave or the hoop drill.

Interior ≥40 rush snaps, n=36:

- Early 4-second peak vs pressure: ρ ≈ 0.52
- Early peak vs forty: ρ ≈ −0.37
- Adding early peak to forty + weight + draft: pressure R² 0.274 → 0.402, early-peak p≈0.029, n=30
- Residual early peak after those controls: ρ ≈ 0.37, p≈0.043
- 2025 holdout fails: early-peak vs pressure ρ ≈ −0.15, n=11

## WR / DB

A 974-test WR/TE/DB increment screen produces no BH FDR survivor at q<0.10.

A pre-specified 26-test family found year-unstable or detector-sensitive hits:

- Comeback brake looked strong with a heading-change detector, then collapsed after a stem-plant detector that ignores 2025 clip tails. Reliability of the repaired brake is high (attempt ρ ≈ 0.80, n=12), but brake vs break separation is ρ ≈ −0.13. Withdrawn.
- Curl speed-drop vs break separation survives increment (ρ ≈ 0.39, p≈0.004) and 2025 (ρ ≈ 0.65, n=13), but 2023 and 2024 do not. Year-centering does not rescue 2023–2024. Curl throttle does not translate to Sunday break speed or Sunday brake. Not frozen.
- Slant path efficiency fails the 2025 sign check.

## Next work

1. Recheck 2025 OL wave clips, which are shorter than 2023–2024, against sack and pressure.
2. Build better DB coverage outcomes than mean EPA and tackle rate.
3. Freeze the writeup only after a holdout that survives year, detector, and leave-one-player checks.
