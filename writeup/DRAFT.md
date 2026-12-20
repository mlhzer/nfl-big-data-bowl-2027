# What Combine tracking can and cannot rank

**Unfrozen working draft. Not a submission.** Numbers below are local verified results. No Combine metric is frozen.

The stopwatch records that a drill happened. Tracking records how. This project asks whether Combine 10 Hz traces add a regular-season ranking after forty, size, and draft slot. The honest current answer is mixed: Sunday EDGE tracking validates the measurement layer, and several Combine clocks look useful in pooled samples, then fail year, position, reliability, or football-sense checks.

## Data rules

Combine `dis` is metres; game `dis` is yards. Path length is rebuilt from `x`/`y`. Acceleration is unsigned, so braking comes from signed speed change. `dir` is masked below about 1.5 yd/s. Outcomes use regular-season snaps only. The sample is 510 prospects from the 2023–2025 Combines.

Onset-aligned tracking time to 40 yards reconstructs the official forty at ρ ≈ 0.90, n=363. Median absolute error is 0.19 s. Tracking is slower because the clock starts at the first frame ≥1 yd/s. 205 of 793 forty clips end before 40 yards after that onset. Two clips restart. Three-cone time to 20 yards tracks the official cone at ρ ≈ 0.73, n=148. Short-shuttle clips do not cover the official 20-yard path: median span is 7.3 yd, and only 1 of 223 events reaches 20 yards. The measurement layer is real for the forty and incomplete for the shuttle. A reconstructed stopwatch is still the official time, not a new trait.

## Sunday EDGE tracking is the validation layer

EDGE players with at least 40 rush snaps, n=48:

- First-second displacement vs official get-off: ρ ≈ −0.84
- First-second displacement vs quick pressure: ρ ≈ 0.48

That is the clean translation result. EDGE get-off holds in every class: 2023 ρ ≈ −0.92, 2024 ρ ≈ −0.76, 2025 ρ ≈ −0.73. DL ≥40 rush snaps, n=85: Sunday first-second displacement vs get-off is ρ ≈ −0.89 and vs pressure is ρ ≈ 0.55. Get-off holds inside EDGE (ρ ≈ −0.84, n=48) and interior (ρ ≈ −0.77, n=37). Pressure is weaker inside position, and 2025 EDGE is ρ ≈ 0.16, n=12. Combine EDGE hoop and pass-rush features do not currently beat forty, weight, and draft slot. Hoop time-to-5 is a late-finish threshold, not a first-step clock. Thomas Incoom is the only DL who reaches 5 yd/s in the first 4 seconds of the hoop drill; his trace is continuous, and the drill itself is setup plus finish. Pass-rush time-to-5 is a real curved rush clock (median 1.9 s) and still fails EDGE, 2024, reliability, and the residual after forty.

## OL wave plant-burst is a real but unstable lead

`FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE` is a slide-shuffle, then a late finish sprint. Peak speed is always in the last 2 seconds. Median time-to-5 is 13.3 s. The useful quantity is not finish speed. `burst_1s` starts from a near-stop (median 0.42 yd/s), and 96% of those bursts happen before the finish sprint.

OL with at least 40 pass-block snaps, n=73:

- Burst vs sack rate: ρ ≈ −0.41
- Snap-weighted rank correlation: ρ ≈ −0.38
- Burst vs official forty: ρ ≈ 0.03 on the ≥80 snap subset
- Residual burst vs sack after forty, weight, and draft: ρ ≈ −0.36, n=54

Rookie-season OL outcomes, n=61: ρ ≈ −0.36, and all three classes keep the negative sign. Same NFL season 2025, n=62: ρ ≈ −0.31.

Pooled OL sack links also keep a similar sign in every NFL season: 2023 ρ ≈ −0.32 n=18; 2024 ρ ≈ −0.34 n=41; 2025 ρ ≈ −0.31 n=62. The position carrying that sign still changes: 2024 tackles are near zero, and 2025 guards are near zero.

That pooled story does not survive the next cuts. Career tackles carry the sack link (ρ ≈ −0.41, n=30). Guards do not clear p=0.05. Rookie tackles, n=24, are only ρ ≈ −0.20. 2024 tackles miss both 2024 and 2025. 2025 guards miss. The 2024 class sack link fades in 2025 because 2024 and 2025 sack rates barely agree (ρ ≈ −0.05, n=15). The wave drill has one attempt per player, so reliability is unknown. Sunday OL first-second displacement is a distress signal, not a clean set skill, and Combine wave burst does not translate to that Sunday quantity.

## Other OL drills

Pass-pro mirror time-to-2 vs career sack is ρ ≈ −0.23, n=73, with a negative sign in every class. It is independent of forty and of wave burst. Every clip peaks in the last 2 seconds. In 62% of events, speed falls back below 1 yd/s before the first 2 yd/s frame, so time-to-2 waits for a later shuffle cycle. Only 38% of first-second peaks reach 2 yd/s. The clean-event sack link is ρ ≈ −0.04, n=27. That split is a measurement diagnosis, not a recut. Rookie-season sack is only ρ ≈ −0.13, n=61, and 2023 rookies reverse. The sack link appears only in the 2025 NFL season (ρ ≈ −0.36, n=62). The 2023 and 2024 seasons are near zero. A one-season link is not a Combine ranking. The sign says a slower clock tracks fewer sacks. One attempt, no reliability check. Unfrozen.

PASS_RUSH_DROP brake drop vs pressure is ρ ≈ 0.35, and every class keeps the sign. Attempt reliability is ρ ≈ 0.00. Withdrawn.

Fold-pull clocks do not rank pass-block outcomes. Peak pull speed tracks forty.

## CB pedal clock fails measurement and year checks

CB 45-degree time-to-5 is an early event (median 2.0 s). It is a straight-stem clock, not a transition clock: 99.6% of events reach 5 yd/s before the 1.0-yard y-break, median |y| displacement at that frame is 0.13 yd, and the y-break arrives 2.1 s later. Time-to-5 vs y-break is ρ ≈ 0.01. Pooled time-to-5 vs coverage EPA is ρ ≈ −0.53, n=41. 2023 is ρ ≈ −0.06. 2023 attempt reliability is ρ ≈ −0.30, and the median attempt gap is larger than the class IQR. The later y-break is more reliable (attempt ρ ≈ 0.59, n=119) and does not rank coverage EPA (ρ ≈ 0.09). Post-break burst reliability is ρ ≈ 0.25.

The 2024 class career link is a year-2 result: 2024-season EPA ρ ≈ −0.01, n=17; 2025-season EPA ρ ≈ −0.69, n=17. Career EPA tracks 2025, not 2024. Sunday translation exists in the pooled sample and in the 2024 class, including 2024 rookies, but movement translation is not a stable EPA ranking.

LINE / LINE_DRILL time-to-5 is more reliable (attempt ρ ≈ 0.50) and tracks career EPA at ρ ≈ −0.46, n=40. Every LINE clip is still straight at time-to-5, median y-range is 0.72 yd, and 71% of clips never leave a 1.0-yard y band. LINE and 45-degree time-to-5 correlate at ρ ≈ 0.68 because both are stem-acceleration clocks. 2024 rookies show ρ ≈ −0.42, unlike the pedal clock. 2023 still misses. Unfrozen.

The 90-degree break clock keeps a negative career sign in every class, including 2023 (ρ ≈ −0.43, n=12). Complete cases, n=36: residual after forty, size, and draft ρ ≈ −0.45; EPA R² 0.128 → 0.328. Season splits still fail: 2023 rookies reverse and 2024 rookies are near zero.

Onset-aligned football sense: every event reaches 5 yd/s after the 1.0-yard y-break. Median break is 1.8 s and median break-to-5 is 0.4 s. Time-to-5 tracks break time at ρ ≈ 0.91. Break-to-5 vs EPA is near zero, and time-to-5 vs EPA after break time is ρ ≈ 0.05. The career link lives in when the corner leaves the stem. Break time vs career EPA is ρ ≈ −0.48, with a negative sign in every class, including 2024 at only ρ ≈ −0.16. 2023 rookies reverse. 2023 break IQR is 0.10 s. Named sense stays mixed: Quinyon Mitchell is fast-break and negative-EPA. Do not switch the locked primary after seeing these outcomes. Unfrozen.

## Remaining position drills

Safeties do not show the CB pedal link (45-degree ρ ≈ −0.02, n=31). Remaining WR break routes do not produce a year-stable speed-drop ranking. TE block-explosion samples are too small.

Interior front-start wave early 4-second peak vs pressure is ρ ≈ 0.52, n=36, and fails 2025 (ρ ≈ −0.15, n=11). Football sense: 2023–2024 clips usually reach 5 yd/s in the first 4 seconds; 2025 clips usually do not, and time-to-5 becomes a late finish. Unfrozen.

DL body-control first-second displacement vs pressure keeps a pooled increment after forty, weight, height, and draft (residual ρ ≈ 0.25, n=66). 99% of clips peak in the last 2 seconds, and median time-to-5 is 3.2 s, so the locked clock is early controlled movement before a late finish. EDGE does not carry that link (ρ ≈ 0.08, n=44). Interior 2025 reverses (ρ ≈ −0.04, n=17). Get-off does not survive the same controls. Combine displacement vs Sunday first-second rush displacement is ρ ≈ 0.32, n=81. Translation is not a 2025 ranking. Unfrozen.

Long-pull time-to-5 vs pressure is ρ ≈ −0.29, n=60, with a negative sign in every class. Every clip peaks in the last 2 seconds, and time-to-5 arrives a median 1.6 s after the pull-turn speed minimum, so the clock is finish acceleration after the pull. 2025 carries the hit, and sack is near zero. Unfrozen.

WR gauntlet peak speed repeats across attempts and still does not rank separation. Post-corner time-to-5 is stem acceleration before the heading-change break. The clock IQR is 0.10 s, and 2025 right-route stems are diagonal. Right-route time-to-5 vs separation is ρ ≈ 0.10, n=52, and 2025 reverses. Over-shoulder, TE routes, speed-out analogues, DB gauntlet, and DL back-pedal clocks do not survive year or sample checks. The 2025 flat-wheel recovery clock is n=11 and does not rank get-off or pressure. Short-zone first-second displacement vs DL coverage EPA is ρ ≈ −0.47, n=13. That sample is too thin to freeze.

DL short-zone first-second displacement vs pressure keeps a residual ρ ≈ 0.52, n=24, and translates to Sunday displacement at ρ ≈ 0.52, n=29. Attempt reliability is only ρ ≈ 0.38. Three clips start already sprinting. A gather-aligned repair keeps get-off ρ ≈ −0.51 and pressure ρ ≈ 0.39. 2023 pressure misses. Football sense: the locked clock is the opening drop from rest. 2023–2024 traces then mix one-way and return paths, and 31 of 36 players mix both. The locked 2025 inside analogue always returns; 2025 forward is one-way. Do not switch that analogue after seeing the holdout. The locked 2025 inside analogue is n=10, get-off ρ ≈ −0.42, pressure ρ ≈ 0.24. Byron Young is low-displacement and still high-pressure. Removing three |z|>2 players after seeing the board drops the pressure link to ρ ≈ 0.29. Unfrozen.

## WR / DB screens

A large WR/TE/DB increment screen has no FDR survivor. Comeback brake collapsed after a stem-plant detector. Curl throttle is year-unstable and does not translate to Sunday.

## What a scout can use today

Use Sunday DL first-second displacement as a get-off measurement check, including inside EDGE and interior. Get-off is itself a first-movement clock. After forty, Sunday displacement still ranks get-off at ρ ≈ −0.82, n=69. Leave-one-player get-off rho stays between −0.90 and −0.89. Team-adjusted get-off is ρ ≈ −0.74. After get-off, Sunday displacement still ranks pressure at ρ ≈ 0.28, n=85. Do not treat that pooled pressure link as a 2025 EDGE ranking. The official forty already ranks DL get-off (ρ ≈ 0.71, n=69) and keeps that sign in every class. OL forty vs sack is weaker (ρ ≈ −0.25, n=59) and 2024 reverses. CB forty vs coverage EPA is ρ ≈ 0.16, n=36. Sunday OL first-second displacement tracks distress and fails the 2025 sack check. Sunday WR first-second displacement vs separation is ρ ≈ 0.43, n=59, with a positive sign in every class. That board tracks cushion, and the play-level link is tiny. Do not rank 2025 OL or CB prospects from a single Combine clock until a holdout survives year, detector, position, and football-sense checks.

## Next work

Keep sack rate as the OL primary and report the tackle/guard and rookie-tackle failures. Treat pass-pro time-to-2 as a 2025-season pattern only. Keep BODY_CONTROL pressure unfrozen after the EDGE and 2025 interior misses. Do not freeze the writeup.
