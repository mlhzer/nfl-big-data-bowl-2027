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

`PASS_RUSH_DRILL` is a short curved rush from rest. SKILL_DRILLS_DL, n=217: every clip reaches 5 yd/s, median onset time-to-5 is 1.9 s, median path is 21.9 yd, and median duration is 4.4 s. Late-peak share is 99.5% because the clips are short, not because the rush is a late finish. Time-to-5 attempt reliability is only ρ ≈ 0.32, n=102. DL ≥40, n=82: time-to-5 vs get-off ρ ≈ 0.26; vs forty ρ ≈ 0.39. After forty, weight, height, and draft, the get-off residual reverses (ρ ≈ −0.13, n=66). EDGE time-to-5 vs get-off is ρ ≈ −0.05, n=45. 2024 reverses (ρ ≈ −0.03, n=25). Do not freeze.

Sunday tracking still validates inside EDGE (≥40 rush snaps, n=48):

- First-second displacement vs official get-off: ρ ≈ −0.84
- First-second displacement vs quick pressure: ρ ≈ 0.48
- Get-off holds in every class: 2023 ρ ≈ −0.92 n=22; 2024 ρ ≈ −0.76 n=14; 2025 ρ ≈ −0.73 n=12
- Quick pressure keeps a positive sign, but 2025 is ρ ≈ 0.25, n=12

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

Tackles ≥40 snaps, n=30: burst vs sack ρ ≈ −0.41, p≈0.025. Guards n=32: ρ ≈ −0.24, p≈0.19. Centers n=11: ρ ≈ −0.23. The career OL link is tackle-led. Year-by-position signs are not stable: 2023 tackles ρ ≈ −0.67 n=8; 2024 tackles ρ ≈ 0.05 n=13; 2024 guards ρ ≈ −0.79 n=8; 2025 tackles ρ ≈ −0.70 n=9; 2025 guards ρ ≈ 0.09 n=12; 2024 centers ρ ≈ 0.71 n=6. The five-yard wave drill has one attempt per player, so attempt reliability is unavailable. The 2025 tackle p-value is fragile: dropping Ozzy Trapilo, Anthony Belton, Aireontae Ersery, or Jalen Travis leaves ρ between −0.60 and −0.57 with p≥0.12. The 2025 multivariate holdout still ranks backward. Complete-forty OL ≥40, n=59: leftover burst vs leftover sack after forty is ρ ≈ −0.37, p≈0.004. Year leftovers stay negative and none clear p=0.05: 2023 ρ ≈ −0.33 n=20; 2024 ρ ≈ −0.16 n=21; 2025 ρ ≈ −0.24 n=18. Tackle leftover is ρ ≈ −0.39, n=24, p≈0.056. Guard leftover is ρ ≈ −0.14, n=25. Do not freeze this metric.

Detector check, OL ≥40, n=73: 0.8 s burst vs sack ρ ≈ −0.42; locked 1.0 s burst ρ ≈ −0.41; 1.2 s burst ρ ≈ −0.33. The three windows correlate above 0.90. All three keep a negative sack sign in every class. 2025 stays short of p=0.05 on every window. Tackle sack rho is −0.41 on the locked 1.0 s window and about −0.29 on the 0.8 s and 1.2 s windows. Do not switch the locked 1.0 s window after seeing these companions.

Leave-one-player, same n=73 board: sack rho stays between −0.46 and −0.40. Dropping Zach Frazier leaves ρ ≈ −0.40. Dropping Roger Rosengarten leaves ρ ≈ −0.46. Pressure leave-one stays between −0.39 and −0.31. Year leave-one stays negative, but 2025 can weaken to ρ ≈ −0.21. Tackle leave-one stays between −0.52 and −0.35. Guard leave-one stays between −0.33 and −0.20. Center leave-one reaches ρ ≈ 0.00 after dropping Jon Gaines. After subtracting the team-season sack rate, burst vs adjusted sack is ρ ≈ −0.19, n=73, p≈0.11. Named sense stays mixed: Zach Frazier is high-burst and low-sack, and Tate Ratledge is low-burst and low-sack. The pooled leave-one check holds. The team-adjusted check, guard ranking, and 2025 sign do not. Do not freeze.

Sunday OL first-second displacement on pass-block snaps is a distress signal, not a clean set skill: more movement tracks higher pressure and sack rates (OL ≥80, ρ ≈ 0.34 / 0.37). Combine wave burst does not translate to that Sunday quantity.

## Interior wave

`FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION` time-to-5 is early (median 3.85 s), unlike the OL wave or the hoop drill. Football sense, n=112: every clip peaks in the last 2 seconds, median plants are 3, and median first plant is 2.5 s. 2023 and 2024 usually reach 5 yd/s in the first 4 seconds (72% and 83%). 2025 usually does not (14%), median first-4-second peak is 4.37 yd/s, and median clip time-to-5 is 7.7 s. 66% of 2025 clips are shorter than 10 s. The 2025 time-to-5 clock is a late finish, not the same wave crossing as 2023–2024. Do not recut the locked early-peak clock after seeing that year split.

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
- Slant path efficiency fails the 2025 sign check. Football sense, n=110: 96% of clips reach 5 yd/s before the 1.0-yard y-break. Median |y| at time-to-5 is 0.27 yd, and median x displacement is 3.48 yd. Median y-break is 1.8 s. Time-to-5 vs y-break is ρ ≈ 0.12. The locked speed clock is stem acceleration, not the slant break. 2025 clips are shorter (median 2.7 s vs 4.5 s and 4.2 s).

## 2025 OL wave clips

2025 five-yard wave clips are shorter (median 12.1 s vs 15.8–16.0 s). Burst still starts before the finish in 84% of 2025 clips, versus 100% in 2023–2024. 2025 OL ≥40 snaps keep the sack-rate sign (ρ ≈ −0.29, n=22) without clearing p=0.05.

## CB 45-degree transition

On `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION`, time-to-5 is an early event: median 2.0 s, 99% before 3 s. It is not a late-finish threshold. It is also not a transition clock. In 99.6% of 241 events, clip-start time-to-5 happens before the 1.0-yard y-break, and the path is still within 1.0 yard of the stem y at that frame. Median |y| displacement at time-to-5 is 0.13 yd. Median x displacement is 5.93 yd. Median y-break is 4.0 s, 2.1 s after time-to-5. Time-to-5 vs y-break is ρ ≈ 0.01, n=41. The locked clock is straight-stem acceleration. The named 45-degree break happens later.

Coverage outcomes here are regular-season pass snaps with a coverage assignment.

Corners with ≥40 coverage pass snaps, n=41:

- Time-to-5 vs coverage EPA: ρ ≈ −0.53, p≈0.0003
- Time-to-5 vs official forty: ρ ≈ −0.09
- Leave-one-out EPA rho stays between −0.59 and −0.50
- Adding time-to-5 to forty + size + draft: EPA R² 0.128 → 0.269, time-to-5 p≈0.022
- Residual time-to-5 vs EPA after those controls: ρ ≈ −0.35, p≈0.038
- 2025 feature holdout: ρ ≈ −0.57, n=10, p≈0.085
- Train 2023–24 / test 2025 model: plus test ρ ≈ 0.62, p≈0.054
- Year split: 2024 ρ ≈ −0.69, n=18; 2025 ρ ≈ −0.50, n=11; 2023 ρ ≈ −0.06, n=12

The sign is not “faster is better.” Slower time-to-5 currently tracks lower, better coverage EPA. Fast-half mean EPA is +0.054; slow-half mean EPA is −0.081. Time-to-5 is almost the same measure as speed at 2.0 s (ρ ≈ −0.94). Speed at 2.0 s vs coverage EPA is ρ ≈ 0.53. Safeties do not show the link.

Sunday translation, same 41 corners:

- Combine time-to-5 vs Sunday first-second coverage displacement: ρ ≈ −0.46, p≈0.002
- Combine speed at 2.0 s vs Sunday first-second displacement: ρ ≈ 0.34, p≈0.030
- Sunday first-second displacement vs coverage EPA: ρ ≈ 0.31, p≈0.049
- Play-level Sunday displacement vs EPA is tiny (ρ ≈ 0.03), so the player-level link is a trait, not a one-snap chase artifact

2023 corners still show no Combine-to-EPA link and no Combine-to-Sunday translation. 2024 carries both. The 2023 miss tracks range restriction: time-to-5 IQR is 0.11 s in 2023 versus 0.42 s in 2024 and 0.35 s in 2025. Without Kelee Ringo, 2023 time-to-5 only spans 1.75–2.05 s and the EPA link is ρ ≈ 0.00, n=11. Continuous speed at 2.0 s has more 2023 spread (IQR 0.22 yd/s) and still does not link to EPA (ρ ≈ −0.03). 2023 median 2.0 s speed is 5.35 yd/s versus 4.87 in 2024, so year scale also differs.

Year-centering does not erase the pooled CB link:

- Year-centered 2.0 s speed vs year-centered coverage EPA: ρ ≈ 0.49, p≈0.001, n=41
- Residual after forty + size + draft: ρ ≈ 0.34, p≈0.045, n=36
- Year-centered speed vs year-centered Sunday displacement: ρ ≈ 0.32, p≈0.043
- Dropping 2023: speed vs EPA ρ ≈ 0.64, n=29; increment p≈0.011, n=24
- 2025 feature holdout stays same-sign (ρ ≈ 0.48, n=11) without clearing p=0.05

The pooled result is not only a year-scale artifact, but 2023 still fails inside the class. Do not freeze.

OL wave year-centering also holds: year-centered burst vs year-centered sack rate ρ ≈ −0.40, n=73. Dropping 2025 clips shorter than 11 s leaves ρ ≈ −0.39, n=68.

## 2023 CB inclusion rule

A CB pedal claim freezes only if 2023, 2024, and 2025 each keep the same coverage-EPA sign at n≥10. Dropping a class after seeing its outcome is not allowed.

That rule fails: 2023 speed-at-2 s vs EPA is ρ ≈ −0.03; 2024 is ρ ≈ 0.65; 2025 is ρ ≈ 0.48.

IQR screens would drop 2023, but those cuts were not locked before the miss was seen, so they are not used to rescue the claim. 2023 is not a clip-length outlier: median 45-degree frames are 116 in 2023, 60 in 2024, and 101 in 2025. Median attempts are 2 in every class.

## OL holdout update

OL ≥40 snaps, n=73: burst vs sack ρ ≈ −0.41. All three classes keep the negative sack sign, but only 2024 clears p=0.05. Train 2023–24 / test 2025 sack model: plus test ρ ≈ 0.15, p≈0.49, n=22. Tackle 2024 still misses (ρ ≈ 0.05, n=13). Do not freeze.

## 2024 tackle miss

2024 tackles with ≥40 snaps, n=13: burst vs sack ρ ≈ 0.05. Pressure is also weak (ρ ≈ −0.18). Sack-rate IQR is only 0.003. Leave-one-out rho stays between −0.20 and 0.17. High-snap 2024 tackles (≥400) flip to ρ ≈ 0.29, n=8. The miss is not a clip-length issue: 2024 tackle wave clips are the longest class (median 17.4 s). The board does not line up: Roger Rosengarten has the highest 2024 burst and a high sack rate; Joe Alt has a low burst and a low sack rate.

## Short 2024 CB clips

2024 45-degree clips are short (median 5.9 s), but every drill event still covers 5 s and every player reaches 5 yd/s. After residualizing on clip duration, 2024 CB speed-at-2 s vs EPA stays ρ ≈ 0.52, p≈0.027, and time-to-5 vs EPA stays ρ ≈ −0.54, p≈0.020. Short 2024 clips do not create the 2024 CB link.

## All-class sign scan

- OL burst vs sack keeps a negative sign in 2023, 2024, and 2025.
- OL burst vs career pressure keeps a negative sign in all three classes. Rookie-season pressure does not: 2023 is ρ ≈ +0.02.
- CB time-to-5 vs EPA keeps a negative sign in all three classes, but 2023 is only ρ ≈ −0.06.
- CB speed-at-2 s fails the sign rule because 2023 is ρ ≈ −0.03.

Same sign is necessary and not sufficient. A near-zero 2023 CB class still blocks a freeze.

## OL season-split and snap weights

Career rates, OL ≥40 snaps, n=73:

- Unweighted burst vs sack: ρ ≈ −0.41
- Snap-weighted rank correlation: ρ ≈ −0.38
- Snap-weighted pressure: ρ ≈ −0.33

Rookie-season outcomes only, n=61: burst vs sack ρ ≈ −0.36, p≈0.005. All three draft classes keep the negative sign: 2023 ρ ≈ −0.32, 2024 ρ ≈ −0.43, 2025 ρ ≈ −0.29. That rookie-season OL result is not a tackle ranking: rookie tackles, n=24, burst vs sack ρ ≈ −0.20, p≈0.36, and burst vs pressure ρ ≈ −0.01.

Same NFL season 2025, all draft classes with ≥40 snaps, n=62: ρ ≈ −0.31, p≈0.014. Inside that season the 2024 class fades to ρ ≈ −0.12, n=20.

The 2023 class keeps about ρ ≈ −0.32 in 2023, 2024, and 2025. The 2025 rookie holdout is still ρ ≈ −0.29, p≈0.19, n=22.

The 2024-class fade is an outcome-stability problem. Among 2024 OL with ≥40 snaps in both seasons, n=15, 2024 sack rate vs 2025 sack rate is ρ ≈ −0.05. The same players keep a 2024 burst-sack link of ρ ≈ −0.38 and a 2025 link of ρ ≈ −0.02. Pressure fades less: 2024 class burst vs pressure is ρ ≈ −0.51 in 2024 and ρ ≈ −0.26 in 2025.

## OL pressure and multi-season rates

Pressure stays a co-outcome. It does not replace sack rate after the fade was seen.

Career pressure, OL ≥40, n=73: ρ ≈ −0.34. All three classes keep a negative career-pressure sign: 2023 ρ ≈ −0.26, 2024 ρ ≈ −0.45, 2025 ρ ≈ −0.20.

Rookie-season pressure, n=61: ρ ≈ −0.22, p≈0.09. 2023 rookies miss (ρ ≈ +0.02, n=18). 2024 rookies hold (ρ ≈ −0.51, n=21). 2025 rookies are ρ ≈ −0.20, n=22.

Same NFL season 2025, n=62: burst vs pressure ρ ≈ −0.40, p≈0.001, stronger than the 2025 sack link. Inside that season the 2023 class is ρ ≈ −0.61, the 2024 class is ρ ≈ −0.26, and 2025 rookies are ρ ≈ −0.20.

2024 class two-season pooled rates, n=27: sack ρ ≈ −0.44, p≈0.023; pressure ρ ≈ −0.45, p≈0.019. 2024 tackles still miss on that two-season board (sack ρ ≈ 0.05, n=13). 2023 class pressure strengthens after the rookie year: 2024 ρ ≈ −0.38, 2025 ρ ≈ −0.61.

Sack-rate year-to-year stability is modest even in the 2023 class: 2023→2024 ρ ≈ 0.39, n=16; 2024→2025 ρ ≈ 0.44, n=18. Pressure is more stable for that class: 2023→2024 ρ ≈ 0.54; 2024→2025 ρ ≈ 0.64. Do not freeze.

## CB season split and 2023 measurement

Career reconstruction of the CB coverage board matches exactly.

The 2024 class career EPA link is a year-2 result. 2024 CBs with ≥40 coverage snaps: time-to-5 vs EPA is ρ ≈ −0.01 in the 2024 season, n=17, and ρ ≈ −0.69 in the 2025 season, n=17. Same 16 players: 2024 ρ ≈ 0.00, 2025 ρ ≈ −0.71. Among those 16, 2024→2025 coverage EPA is ρ ≈ −0.23. Career EPA for this class tracks 2025 EPA (ρ ≈ 0.85, n=17) and not 2024 EPA (ρ ≈ 0.08, n=18).

2023 corners miss every season: 2023 ρ ≈ 0.10, n=9; 2024 ρ ≈ −0.23, n=10; 2025 ρ ≈ −0.14, n=10. High career snaps do not rescue 2023 (ρ ≈ 0.02 at ≥200 snaps, n=10).

2023 time-to-5 is not reliable across attempts: attempt-1 vs attempt-2 ρ ≈ −0.30, n=12. 2024 reliability is ρ ≈ 0.66; 2025 is ρ ≈ 0.64. Median absolute attempt difference is 0.25 s in 2023, larger than the 2023 mean time-to-5 IQR of 0.11 s. That measurement failure is enough to block a CB freeze even before the outcome checks.

## Tackle season split

Career tackles ≥40, n=30: burst vs sack ρ ≈ −0.41. Among existing wave features, burst_1s is the strongest tackle sack link; finish peak is ρ ≈ −0.31.

The career tackle link is not a rookie-year ranking. Rookie tackles: 2023 ρ ≈ 0.09 n=6; 2024 ρ ≈ 0.10 n=9; 2025 ρ ≈ −0.70 n=9. 2023 tackles strengthen later: 2024 ρ ≈ −0.39 n=7; 2025 ρ ≈ −0.71 n=7. 2024 tackles miss both seasons: 2024 ρ ≈ 0.10 n=9; 2025 ρ ≈ 0.07 n=12. Same 8 players with ≥40 snaps in both years keep a positive sack link in 2024 (ρ ≈ 0.31) and 2025 (ρ ≈ 0.36). 2024 tackle sack rates themselves reverse year to year (ρ ≈ −0.36, n=8).

NFL 2025 tackles, all classes, n=28: ρ ≈ −0.45, p≈0.016, carried by 2023 and 2025 draftees. Do not freeze a tackle board.

Sunday translation for the 2024 class is already negative in 2024 (time-to-5 vs first-second displacement ρ ≈ −0.44, n=17) and stronger in 2025 (ρ ≈ −0.62, n=17). Movement translation is not the same as a stable EPA ranking.

Geometry-locked companions do not rescue a transition ranking. Y-break attempt reliability is ρ ≈ 0.59, n=119. Post-break 1-second burst reliability is only ρ ≈ 0.25. Y-break vs coverage EPA is ρ ≈ 0.09, n=41. Post-break burst vs EPA is ρ ≈ 0.21. 2024 y-break vs EPA reverses to ρ ≈ 0.56, n=18. After forty, size, and draft, y-break residual vs EPA is ρ ≈ 0.17, n=36. Do not switch the locked primary to a break clock after seeing these outcomes.

Do not freeze. CB time-to-5 stays unfrozen.

## Follow-up holdout diagnosis

2023 OL rookies, n=18: burst vs pressure ρ ≈ +0.02, burst vs sack ρ ≈ −0.32. Guards keep the sack sign (ρ ≈ −0.42, n=10) and miss pressure (ρ ≈ +0.18). Tackles miss both (n=6). Pressure IQR is 0.034, so the miss is not a collapsed outcome scale.

2024 CB rookies: EPA IQR is 0.098 in 2024 and 0.244 in 2025. Outside corners only, 2024 season ρ ≈ −0.26, n=12; 2025 season ρ ≈ −0.65, n=11. Dropping slot corners does not create a 2024 EPA holdout. Speed at 2.0 s also misses 2024 EPA (ρ ≈ −0.05, n=17) and holds in 2025 (ρ ≈ 0.65).

2023 CB clocks fail every variant against career EPA: first attempt ρ ≈ −0.03, second ρ ≈ −0.20, mean ρ ≈ −0.06, min ρ ≈ +0.08, max ρ ≈ −0.24, speed-at-2 s ρ ≈ −0.03. Speed at 2.0 s is also unreliable in 2023 (attempt ρ ≈ −0.30; median absdiff 0.48 yd/s versus mean-speed IQR 0.22). 2024 and 2025 speed reliability stays above 0.67.

## Pass-pro mirror clocks

`PASS_PRO_MIRROR_DRILL` and `PASS_PRO-MIRROR_DRILL` are the same drill under two names. 121 OL players have one attempt each. Clocks are onset-aligned at the first frame ≥1.0 yd/s.

Football sense: every clip peaks in the last 2 seconds, so peak speed is a finish sprint. Median x-range is 5.8 yd and median y-range is 3.8 yd. Time-to-2 is a clean first-kick clock only when speed stays at or above 1 yd/s from onset until 2 yd/s. In 62% of events, speed falls back below 1 yd/s before the first 2 yd/s frame, so the clock waits for a later shuffle cycle. Only 38% of first-second peaks reach 2 yd/s. Median time-to-2 is 0.4 s on the clean events and 1.5 s on the events that drop first. 2023 drop share is 73%. The locked OL ≥40 sack link remains ρ ≈ −0.23, n=73. On the clean subset it is ρ ≈ −0.04, n=27; on the dropped subset it is ρ ≈ 0.03, n=46. That split is a measurement diagnosis. It is not a recut of the locked board.

OL ≥40, n=73:

- First-second displacement vs sack ρ ≈ 0.23; vs pressure ρ ≈ 0.26. More early movement tracks worse outcomes. 2023 sack sign reverses (ρ ≈ −0.18).
- Time-to-2 vs sack ρ ≈ −0.23, p≈0.048. All three classes keep the negative sign: 2023 ρ ≈ −0.15, 2024 ρ ≈ −0.28, 2025 ρ ≈ −0.32. Time-to-2 is independent of start speed (ρ ≈ 0.01) and of wave burst (ρ ≈ −0.11).
- Brake drop vs pressure ρ ≈ 0.28, but 2025 is near zero.

Time-to-2 has the same “slower clock, fewer sacks” shape as the CB pedal clock, and 2025 does not clear p=0.05. 2023 time-to-2 IQR is 0.40 s versus 1.15–1.20 s later. One attempt means no reliability check.

Rookie-season outcomes weaken the career clock. Rookie OL, n=61: time-to-2 vs sack ρ ≈ −0.13, p≈0.33. 2023 rookies reverse (ρ ≈ +0.10). Rookie tackles are ρ ≈ 0.01, n=24. The sack link is a 2025 NFL-season pattern. Time-to-2 vs sack: 2023 season ρ ≈ 0.10, n=18; 2024 season ρ ≈ 0.00, n=41; 2025 season ρ ≈ −0.36, n=62, p≈0.004, every class negative. Complete 2025 cases with forty, n=50: ρ ≈ −0.44; residual after forty, weight, and draft ρ ≈ −0.45; R² 0.047 → 0.113, time-to-2 p≈0.074. Wave burst on that same board is ρ ≈ −0.28. Time-to-2 and wave burst are nearly independent (ρ ≈ −0.10). A one-season link is not a Combine ranking. Do not freeze.

## PASS_RUSH_DROP clocks

120 OL players, usually two attempts. The clip is a short first move, a redirect, then a finish sprint. Median duration is 4.2–4.5 s.

OL ≥40, n=72: brake drop vs pressure ρ ≈ 0.35, p≈0.003, independent of forty and wave burst. All three classes keep the positive pressure sign: 2023 ρ ≈ 0.50, 2024 ρ ≈ 0.45, 2025 ρ ≈ 0.32, p≈0.15.

That pooled hit fails the detector check. Attempt-1 vs attempt-2 brake drop is ρ ≈ 0.00, n=118. First-second displacement reliability is ρ ≈ 0.04. Only finish peak is reliable (ρ ≈ 0.59), and finish peak tracks forty (ρ ≈ −0.32) rather than sack or pressure. Do not freeze.

## Fold-pull clocks

`OL_PULL_DRILL_FOLD_BLOCK_RIGHT` is a short pull, one attempt, median time-to-5 1.6 s. There is no run-block outcome in the player-play table, so the check uses pass-block rates only.

OL ≥40, n=72: first-second displacement vs sack ρ ≈ −0.05; time-to-5 vs sack ρ ≈ 0.15; peak speed vs sack ρ ≈ 0.04. Peak speed tracks forty (ρ ≈ −0.37). Guards do not show a pull-to-pressure link. Year signs are unstable. A run-game pull clock does not rank pass protection here.

## OL run-snap companion

Run snaps are regular-season T/G/C snaps with no pass result and no pressure flag, after dropping nullified plays. Locked outcomes are stuff rate (`yards_gained` ≤ 0), success rate (`yards_gained` ≥ 4), and mean yards. These are team-play outcomes on snaps the lineman is on the field for. They are not a player grade.

OL with ≥40 run snaps, n=69. Official forty vs mean yards is ρ ≈ −0.26, n=56. Wave burst vs success rate is ρ ≈ 0.25, p≈0.040. After forty, weight, height, and draft, residual ρ ≈ 0.30, n=56. All three classes keep a positive success sign: 2023 ρ ≈ 0.25 n=24; 2024 ρ ≈ 0.33 n=25; 2025 ρ ≈ 0.20 n=20. Stuff rate and mean yards do not follow. Long-pull time-to-5, fold-pull first-second displacement, and deep-short first-second displacement do not rank the three locked run outcomes.

That success link does not survive the next cuts. After subtracting the team-season success rate on the same OL run snaps, wave burst vs adjusted success is ρ ≈ 0.10, n=69. Tackles carry the raw link (ρ ≈ 0.45, n=29). Guards are ρ ≈ 0.07, n=31. Centers are ρ ≈ 0.07, n=9. 2024 guards reverse (ρ ≈ −0.57, n=8). Leave-one-out raw rho stays between 0.22 and 0.29. Named sense is mixed: Christian Haynes is high-burst and still at a 0.39 success rate; Tate Ratledge is low-burst and at 0.41. Sack rate stays the OL primary. Do not switch that primary after seeing the run board. Do not freeze.

Sunday first-second displacement on those same run snaps does not repair the board. OL ≥40 run snaps, n=69: Sunday displacement vs success rate is ρ ≈ 0.03; vs team-adjusted success ρ ≈ 0.09. 2025 reverses (ρ ≈ −0.14, n=20). Play-level displacement vs yards gained is ρ ≈ 0.08, n=32,991. Combine wave burst vs Sunday run displacement is ρ ≈ −0.06. The Combine success companion is not a Sunday movement ranking.

## OL wave burst by NFL season

Pooled OL ≥40 snaps keep a similar sack sign in every NFL season:

- 2023: ρ ≈ −0.32, n=18
- 2024: ρ ≈ −0.34, n=41, p≈0.031
- 2025: ρ ≈ −0.31, n=62, p≈0.014

Pressure misses the 2023 season (ρ ≈ 0.02) and then holds in 2024 (ρ ≈ −0.41) and 2025 (ρ ≈ −0.40). The position that carries the sack sign still changes: 2023 guards ρ ≈ −0.42 n=10 and tackles ρ ≈ 0.09 n=6; 2024 tackles ρ ≈ −0.03 n=16; 2025 guards ρ ≈ 0.00 n=26 and tackles ρ ≈ −0.45 n=28. Same-season sack stability does not repair the tackle/guard swap or the 2024-class fade. Do not freeze.

## CB LINE drill

2023 uses `LINE`; 2024–2025 use `LINE_DRILL`. Median time-to-5 is 1.6 s in every class. Attempt reliability of time-to-5 is ρ ≈ 0.50, n=99, from 2024–2025 only. The 11 corners with 2023 LINE tracking each have one attempt, so 2023 reliability is unavailable.

Football sense: every LINE / LINE_DRILL event is still within 1.0 yard of the stem y at onset-aligned time-to-5. Median |y| displacement at that frame is 0.12 yd. Median x displacement is 5.3 yd. Median clip y-range is 0.72 yd, and 71% of clips never leave a 1.0-yard y band. Median x-range is 40.7 yd. The LINE clock is straight-line acceleration, the same family as 45-degree time-to-5. That is why the two clocks correlate at ρ ≈ 0.68.

Corners overlapping the pedal board, n=40: LINE time-to-5 vs coverage EPA ρ ≈ −0.46, p≈0.003. The clock correlates with pedal time-to-5 (ρ ≈ 0.68). Year split: 2023 ρ ≈ −0.12 n=11; 2024 ρ ≈ −0.63 n=18; 2025 ρ ≈ −0.45 n=11. Unlike the pedal clock, 2024 LINE time-to-5 vs 2024-season EPA is ρ ≈ −0.42, n=17, p≈0.09. 2023 LINE time-to-5 IQR is 0.25 s, wider than the pedal clock, and 2023 still misses every season. After residualizing on pedal time-to-5, LINE time-to-5 vs EPA is ρ ≈ −0.26, n=40, p≈0.11. Sunday translation is weak pooled (time-to-5 vs first-second coverage displacement ρ ≈ −0.26, n=40) and 2023 reverses (ρ ≈ 0.27). Do not freeze.

## CB 90-degree break

`BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL` time-to-5 is early (median 2.3 s). Almost every player has one attempt.

Corners ≥40, n=41: time-to-5 vs coverage EPA ρ ≈ −0.44, p≈0.004, independent of forty (ρ ≈ 0.07). All three classes keep the negative sign: 2023 ρ ≈ −0.43, 2024 ρ ≈ −0.14, 2025 ρ ≈ −0.28. Sunday translation is ρ ≈ −0.31, p≈0.050. Completion allowed is weaker (ρ ≈ −0.29, p≈0.066). Career leave-one-out EPA rho stays between −0.50 and −0.40. Dropping Nohl Williams leaves ρ ≈ −0.40. Dropping Maxwell Hairston leaves ρ ≈ −0.50. 2023 leave-one-out keeps a negative career sign, ρ from −0.56 to −0.33. 2024 leave-one can weaken to ρ ≈ −0.01. 2025 leave-one can weaken to ρ ≈ −0.02 after dropping Dorian Strong.

Complete cases with forty, size, and draft, n=36: residual time-to-5 vs EPA ρ ≈ −0.45, p≈0.006. Adding the clock raises EPA R² from 0.128 to 0.328, time-to-5 p≈0.005. That career increment is the strongest remaining CB result.

Season splits still fail the freeze: 2023 rookies ρ ≈ 0.22, n=9; 2024 rookies ρ ≈ −0.04, n=17; 2025 ρ ≈ −0.28, n=11. 2025 time-to-5 IQR is 0.15 s. Named sense is mixed: Kamari Lassiter is slow-clock and negative-EPA, and Maxwell Hairston is fast-clock and still negative-EPA. Slow-half mean EPA is −0.049; fast-half mean EPA is +0.034. Do not freeze.

Onset-aligned football sense: every 90-degree event reaches 5 yd/s after the 1.0-yard y-break. Median onset is 0.4 s; 8% of events stay below 1 yd/s for more than 1.0 s. Median break is 1.8 s, median time-to-5 is 2.3 s, and median break-to-5 is 0.4 s. Time-to-5 tracks break time at ρ ≈ 0.91 and onset-aligned speed at 2.0 s at ρ ≈ −0.98. Break-to-5 vs EPA is ρ ≈ −0.05. After residualizing on break time, time-to-5 vs EPA is ρ ≈ 0.05. The career EPA link lives in when the corner leaves the stem, not in how quickly he reaches 5 yd/s after the break. Clip-start break times mix setup delay with the pedal and are not used.

Onset-aligned break time vs career EPA is ρ ≈ −0.48, n=41. Year signs stay negative: 2023 ρ ≈ −0.55, 2024 ρ ≈ −0.16, 2025 ρ ≈ −0.47. Residual after forty, size, and draft is ρ ≈ −0.53, n=36. Detector checks at 0.75, 1.0, and 1.5 yards keep the career sign. Season splits still fail: 2023 rookies reverse (ρ ≈ 0.40, n=9), 2024 rookies are ρ ≈ −0.19, n=17, and 2024 year-2 is ρ ≈ −0.11. 2023 break IQR is 0.10 s. Attempt reliability is unavailable: only two players have two attempts. Sunday translation is ρ ≈ −0.31, the same as time-to-5. Named sense remains mixed: Lassiter, Abrams-Draine, and Hart are slow-break and negative-EPA, while Quinyon Mitchell and Hairston are fast-break and still negative-EPA. Slow-half mean EPA is −0.047; fast-half mean EPA is +0.065. Do not switch the locked primary from time-to-5 to break time after seeing these outcomes. Do not freeze.

## Remaining CB and OL drills

W_DRILL and BOX_DRILL reach 5 yd/s only after the last plant in 98% of clips, so time-to-5 is a finish clock. The locked clock is 1-second recovery burst after the last plant. Corners ≥40: W recovery vs coverage EPA ρ ≈ −0.24, n=41, p≈0.12; 2023 ρ ≈ 0.04. BOX recovery is ρ ≈ 0.04. Almost every player has one attempt.

TERYL_AUSTIN_DRILL_1 recovery vs EPA is ρ ≈ −0.06, n=39. TERYL_AUSTIN_DRILL_2 recovery vs EPA is ρ ≈ 0.13, n=36.

SCREEN_DRILL onset time-to-5 vs sack is ρ ≈ 0.10, n=71. 2023 is ρ ≈ −0.38; 2024 reverses to ρ ≈ 0.73, n=27. Football sense: clips start near rest, then accelerate, and 97% peak in the last 2 seconds. A mid-sprint reset, speed back below 1 yd/s after first reaching 2 yd/s and before 5 yd/s, is uncommon: 9% in 2023, 19% in 2024, and 0% in 2025. The year difference that remains is the clock itself. Median onset time-to-5 is 1.9 s in 2023 and 2025, and 2.8 s in 2024. Median onset delay is 1.5 s, 1.4 s, and 1.8 s. Peak screen speed tracks forty. Do not freeze.

## Safeties, remaining WR routes, TE, and DL drills

Safeties with ≥40 coverage pass snaps, n=31: 45-degree time-to-5 vs coverage EPA ρ ≈ −0.02; 90-degree ρ ≈ 0.09. The CB pedal clocks do not rank safeties.

Remaining WR break routes use the locked stem-plant speed-drop clock vs break separation. Dagger ρ ≈ −0.13, n=62; post-corner speed-drop median is 0.06, so the detector does not find a plant; speed-out ρ ≈ 0.13, n=42; slot strike ρ ≈ 0.07; slot sail ρ ≈ 0.02; red-zone fade ρ ≈ −0.21. Go-route peak vs mean separation is ρ ≈ −0.11, n=53. None of these clear a year holdout.

Football sense: go, dagger, speed-out, comeback, and curl reach 5 yd/s on a straight stem. Median |y| at time-to-5 is at most 0.10 yd, and every go, dagger, speed-out, and comeback clip reaches 5 before the 1.0-yard y-break. Those speed clocks are stem acceleration. Slot-strike time-to-5 is 2.7 s in 2023 and 1.0 s in 2024–2025. Median plant is 2.7 s, and median plant speed is 0.90 yd/s. In 2023, 81% of clips reach 5 yd/s after that plant. In 2024 and 2025, 64% and 73% reach 5 before the plant. The pooled clock mixes stem acceleration and post-plant recovery. A y-only break detector is not used on diagonal stems such as post-corner left, slot sail, or red-zone fade.

TE `BLOCK_EXPLOSION` is a short clip (median 5.0 s, median peak 2.2 yd/s). TE pass-block snaps with pressure flags are too rare for a ≥40 ranking. Targets ≥20, n=16: first-second displacement vs mean separation ρ ≈ −0.58. Year cells are n≤6. Do not rank TEs from that sample.

DL ≥40 rush snaps, n=81:

- `BODY_CONTROL_DRILL` first-second displacement vs get-off ρ ≈ −0.29; vs pressure ρ ≈ 0.31. Peak speed tracks forty (ρ ≈ −0.77). Football sense: 99% of clips peak in the last 2 seconds, median time-to-5 is 3.2 s, and only 12% reach 5 yd/s before 2 s. Median first-second displacement is 2.63 yd, and speed does not fall back below 1 yd/s in that window. The locked clock is early controlled movement before a late finish, not a first-step get-off. After forty, weight, height, and draft, displacement vs get-off residual is ρ ≈ −0.07. Displacement vs pressure residual is ρ ≈ 0.25, p≈0.039, R² 0.328 → 0.388. EDGE displacement vs pressure is ρ ≈ 0.08, n=44. Interior is ρ ≈ 0.35, n=37; interior residual ρ ≈ 0.41, n=31. Interior years: 2023 ρ ≈ 0.23 n=9; 2024 ρ ≈ 0.74 n=11; 2025 ρ ≈ −0.04 n=17. Pooled 2025 pressure is ρ ≈ 0.13. Almost every player has one attempt.
- `RUN_AND_CLUB_DRILL` displacement vs get-off ρ ≈ −0.31. Residual after controls is ρ ≈ 0.06. Interior displacement vs get-off reverses (ρ ≈ 0.20). Football sense: median duration is 7.0 s, 88% of clips reach 5 yd/s, and median time-to-5 is 5.7 s. 99% of those clips have a club-turn speed minimum before time-to-5. Median turn is 4.7 s, median turn speed is 1.32 yd/s, and time-to-5 arrives 1.0 s later. First-second displacement is the opening run, and time-to-5 is late recovery after the club.
- `FOUR_BAG_AGILITY_DRILL` peak speed tracks forty (ρ ≈ −0.76). Peak vs get-off residual reverses to ρ ≈ 0.25. Football sense: every clip peaks in the last 2 seconds, median duration is 10.45 s, and median onset time-to-5 is 7.95 s. Peak speed is the late finish after bag work, not a first step. 2025 clips are shorter (median 9.3 s versus 10.8 s and 11.0 s). Two clips start already above 2 yd/s.

Do not freeze a remaining DL clock.

BODY_CONTROL first-second displacement vs Sunday first-second rush displacement is ρ ≈ 0.32, n=81, p≈0.003. 2024 ρ ≈ 0.58; 2025 ρ ≈ 0.39; 2023 ρ ≈ 0.25. EDGE translation is ρ ≈ 0.11; interior is ρ ≈ 0.36. Sunday first-second displacement vs pressure is ρ ≈ 0.54 and vs get-off is ρ ≈ −0.89, so the Sunday quantity is real. Season pressure: 2024 class holds in 2024 (ρ ≈ 0.44, n=22) and 2025 (ρ ≈ 0.56, n=21). 2025 rookies are ρ ≈ 0.13, n=28. Interior 2025 rookies are ρ ≈ −0.04, n=17. Translation is not a 2025 ranking.

Long-pull `OL_PULL_DRILL_LONG_PULL_RIGHT` time-to-5 vs pressure is ρ ≈ −0.29, n=60, p≈0.023. Sack is ρ ≈ −0.07. Year pressure signs stay negative, but 2023 ρ ≈ −0.18 and 2024 ρ ≈ −0.19; 2025 carries the pooled hit (ρ ≈ −0.57, n=22). Football sense: every clip peaks in the last 2 seconds, median time-to-5 is 3.1 s, and every event has a pull-turn speed minimum before that clock. Median turn is 1.9 s and median time-to-5 arrives 1.6 s later. The locked clock is finish acceleration after the pull, not the pull itself. Deep-short pull clocks do not rank sack or pressure. Do not freeze a pull clock.

## Remaining gauntlet, over-shoulder, TE routes, and DL pedal

WR gauntlet peak speed is reliable across attempts (ρ ≈ 0.59, n=93) and still does not rank mean separation (ρ ≈ −0.12, n=59) or catch rate. Over-shoulder peak vs separation is ρ ≈ −0.23, n=56; 2023 ρ ≈ −0.44 and 2025 ρ ≈ −0.01.

TE hook speed-drop vs mean separation is ρ ≈ 0.40, n=18. Year cells are n≤7. TE corner and wheel samples with ≥20 targets are n=10 and n=17. Do not rank TEs from those boards.

DB gauntlet peak vs coverage EPA is ρ ≈ −0.05, n=41. DL `BACK_PEDAL_AND_REACT` is a break clock: every SKILL_DRILLS_DL event reaches 5 yd/s after the 1.0-yard y-break. Median break is 1.35 s and median time-to-5 is 2.15 s. Time-to-5 vs get-off remains ρ ≈ 0.12, n=41. Break time vs get-off is ρ ≈ −0.02. First-second displacement vs get-off is ρ ≈ −0.25, p≈0.11, and 2023 reverses (ρ ≈ 0.19, n=17). Displacement vs pressure is ρ ≈ 0.25, p≈0.11; 2023 reverses, and the residual after forty, size, and draft is ρ ≈ 0.05, n=31. Attempt reliability is unavailable. Do not freeze.

TE gauntlet peak is reliable (ρ ≈ 0.66, n=40) and does not rank mean separation (ρ ≈ −0.34, n=18). Year cells are n≤7. WR circus-route peak vs separation is ρ ≈ −0.32, n=14, and the drill exists only in 2025.

## Remaining unused WR and TE routes

WR `POST_CORNER_ROUTE_LEFT` exists in 2023–2024. Stem-plant speed-drop vs break separation is ρ ≈ 0.03, n=48. The 2024 `SPEED_OUT_LEFT` analogue vs break separation is ρ ≈ 0.10, n=20. The combined speed-out family, including 2023/2025 `SPEED_OUT_ROUTE_LEFT`, is ρ ≈ 0.10, n=62.

TE in-route speed-drop vs break separation is ρ ≈ −0.04, n=17. TE flat-route median speed-drop is 0.27, so the stem-plant detector barely finds a plant; drop vs break separation is ρ ≈ −0.10, n=18. TE end-zone fade peak vs mean separation is ρ ≈ 0.17, n=9. TE over-shoulder peak vs mean separation is ρ ≈ −0.16, n=18. Football sense: corner, in, and hook traces keep a nearly straight stem through time-to-5. Flat, fade, wheel, and over-shoulder stems move in y from the start, so a y-only break is not a plant. Do not rank TEs from those boards.

## WR post-corner stem clocks

`POST_CORNER_ROUTE_LEFT` and `POST_CORNER_ROUTE_RIGHT` reach 5 yd/s on every event. Median onset time-to-5 is 0.9 s on the left route and 0.8 s on the right route. A 25-degree heading-change break arrives later: median 1.8 s left and 2.3 s right. Time-to-5 happens before that break on 99% of left clips and every right clip. The locked speed clock is stem acceleration, not the corner break.

The stems are not the same shape. Left-route median |y| change in the first second after onset is 1.42 yd, and median heading is −23 degrees. Right-route 2023–2024 stems stay nearly straight: median |y| change 0.13–0.17 yd, and no clip moves more than 0.5 yd in y. Every 2025 right-route clip moves more than 0.5 yd in y in that first second, median |y| change 1.16 yd, and median heading is +19 degrees. Median heading-change break is 2.8 s in 2025 versus 1.5–1.6 s in 2023–2024. A y-only break detector is not used on these diagonal stems. Do not pool 2025 right-route geometry with 2023–2024.

Time-to-5 IQR is 0.10 s, one tracking frame. Attempt-1 values take only two clocks, so Spearman reliability is undefined. One 2023 left clip starts at 1.59 yd/s, gathers to rest, then restarts; locked onset time-to-5 is 2.8 s. That clip is reported. The clock is not recut after the holdout.

WR targets ≥20: right-route time-to-5 vs mean separation is ρ ≈ 0.10, n=52. 2023 ρ ≈ 0.19 n=24; 2024 ρ ≈ 0.13 n=18; 2025 ρ ≈ −0.50 n=10. After forty, weight, height, and draft, residual ρ ≈ 0.06, n=48. Left-route time-to-5 vs mean separation is ρ ≈ −0.10, n=45. Heading-change break vs separation is ρ ≈ −0.19 right and ρ ≈ −0.05 left. Do not switch the locked primary after seeing those companions. Do not freeze.

## Slot sail and red-zone fade

`SLOT_SAIL_ROUTE_RIGHT`, n=106: 99% reach 5 yd/s. Median onset time-to-5 is 0.8 s, and the IQR is 0.10 s. Median |y| change in the first second is 1.73 yd, median heading is +29 degrees, and 98% of clips move more than 0.5 yd in y. Median heading-change break is 1.9 s. Time-to-5 arrives before that break on 98% of clips. The locked clock is diagonal stem acceleration. Three clips are not clean starts: two 2024 clips gather or restart before the route, with onset time-to-5 of 6.3 s and 10.2 s, and one 2025 clip starts at 4.54 yd/s and never reaches 5. Those clips are reported. The clock is not recut after the holdout.

WR targets ≥20: sail time-to-5 vs mean separation is ρ ≈ −0.09, n=53. 2023 ρ ≈ −0.32 n=23; 2024 ρ ≈ −0.07 n=18; 2025 ρ ≈ 0.26 n=12. After forty, weight, height, and draft, residual ρ ≈ 0.02, n=49. Attempt-1 reliability is undefined because those values take only two clocks. Do not freeze.

`RED_ZONE_FADE_RIGHT`, n=112: every clip reaches 5 yd/s. Median onset time-to-5 is 1.4 s, IQR 0.32 s. The stem is a continuous diagonal toward the sideline. Median late-heading change from the first-second stem is about 7 degrees, and only 35% of clips show a 25-degree heading-change break. 2025 median start speed is 0.88 yd/s, and 27% of 2025 clips start at or above 1 yd/s. Time-to-5 is fade-stem acceleration, not a break clock.

WR targets ≥20: fade time-to-5 vs mean separation is ρ ≈ −0.13, n=54. 2023 ρ ≈ 0.04 n=24; 2024 ρ ≈ −0.54 n=18; 2025 ρ ≈ −0.37 n=12. The 2023 class does not keep the sign. After forty, weight, height, and draft, residual ρ ≈ −0.08, n=50. Do not freeze.

## Linebacker skill drills

2023 is the only class with `SKILL_DRILLS_LB` tracking. Four players appear. Drill samples are 3–4 players, except short-zone with 14 events from those same four players. Do not rank linebackers from those boards.

## CB man and zone companions

Locked CB primary stays career coverage EPA vs 90-degree time-to-5, ρ ≈ −0.44, n=41. Complete-forty CB, n=36: leftover time-to-5 vs leftover EPA after forty is ρ ≈ −0.42, p≈0.010. Year leftovers stay negative and none clear p=0.05: 2023 ρ ≈ −0.27 n=12; 2024 ρ ≈ −0.13 n=14; 2025 ρ ≈ −0.54 n=10. Do not freeze. Man and zone EPA are companion splits. Man snaps ≥20, n=37: time-to-5 vs man EPA is ρ ≈ −0.30, p≈0.07. 2023 reverses (ρ ≈ 0.09, n=11). Zone snaps ≥20, n=41: time-to-5 vs zone EPA is ρ ≈ −0.37, p≈0.016. 2024 is ρ ≈ −0.12 and 2025 is ρ ≈ −0.02. Neither split repairs the season-split failure. Do not switch the locked primary. Do not freeze.

## Sunday DL holdouts

DL ≥40 rush snaps, n=85. Locked first-second displacement vs get-off remains ρ ≈ −0.89. Displacement IQR is 0.35 yd. Median speed at snap is 0.23 yd/s, so the locked window starts near rest. Play-level displacement vs get-off is ρ ≈ −0.77, n=33,051. Play-level displacement vs pressure is only ρ ≈ 0.13.

Official forty vs get-off is ρ ≈ 0.71, n=69. Sunday displacement vs forty is ρ ≈ −0.73. After forty, Sunday displacement vs get-off is ρ ≈ −0.82, n=69. After forty, weight, height, and draft, ρ ≈ −0.77. Year residuals after forty stay negative: 2023 ρ ≈ −0.82 n=27; 2024 ρ ≈ −0.77 n=24; 2025 ρ ≈ −0.74 n=18. Leave-one-player get-off rho stays between −0.90 and −0.89. EDGE leave-one stays between −0.86 and −0.83. Interior leave-one stays between −0.82 and −0.75.

Pressure after forty is ρ ≈ 0.35, n=69. After forty, weight, height, and draft, ρ ≈ 0.40. After subtracting the team-season pressure rate, ρ ≈ 0.48, n=85. Leave-one-player pressure rho stays between 0.54 and 0.58. 2025 EDGE pressure remains the weak cell already recorded. Do not treat the pooled pressure board as a 2025 EDGE ranking.

Window detector, same n=85 board: 0.8 s vs get-off ρ ≈ −0.87; locked 1.0 s ρ ≈ −0.89; 1.2 s ρ ≈ −0.88. The 0.8 s and 1.2 s windows correlate with the locked window at ρ ≈ 0.98 and 0.99. All three keep the get-off sign in every class. Do not switch the locked 1.0 s window.

Same-season boards, ≥20 rush snaps in that NFL season, n=148 player-seasons: displacement vs get-off ρ ≈ −0.88; vs pressure ρ ≈ 0.46. NFL-season get-off signs stay near −0.87 to −0.88. The 2023 class career displacement vs later get-off stays near −0.85 in 2023, 2024, and 2025. Displacement year-to-year stability is ρ ≈ 0.78 for 2023–2024, n=21; ρ ≈ 0.67 for 2023–2025, n=18; ρ ≈ 0.80 for 2024–2025, n=41. Named sense on the career board still lines up: Chop Robinson and Will Anderson sit at the fast end with get-off near 0.84 s; Keondre Coburn and P.J. Mustipher sit at the slow end with get-off above 1.19 s. Javon Solomon is also high-displacement, with get-off 0.96 s. Get-off remains partly a first-movement measurement check. Do not freeze a Combine ranking from this Sunday board.

## Sunday DL detector check

DL ≥40 rush snaps, n=85. Locked primary remains first-second displacement vs get-off, ρ ≈ −0.89. Companion clocks keep the get-off sign in every class: first-second peak speed ρ ≈ −0.80, first-second burst ρ ≈ −0.74, and time to 2 yards ρ ≈ 0.83. Peak speed and burst correlate with displacement at ρ ≈ 0.89 and 0.82. Time to 2 yards correlates at ρ ≈ −0.91. None of the companions beat the locked displacement clock on the pooled get-off board. Do not switch the primary.

## Non-blitz get-off snaps

Get-off snaps with `blitzing` false, n=8,185: pressure share is 0, and only 0.6% have a pass result. These snaps are not a pass-rush pressure sample. DL ≥40 on that subset, n=51: displacement vs get-off is ρ ≈ −0.68. Year signs stay negative, and 2025 is n=10. Pressure is undefined because every player rate is zero. Do not use the non-blitz subset as a pressure board.

## DL blitz companion

Blitz snaps are regular-season DL snaps with `blitzing` true. DL ≥40 blitz snaps, n=81. Sunday first-second displacement vs get-off is ρ ≈ −0.91, and every class keeps that sign. That remains a first-movement measurement check.

Displacement vs blitz pressure is ρ ≈ 0.72. All three classes keep a positive sign above 0.70. After forty, weight, height, and draft, residual ρ ≈ 0.47, n=65. After get-off, ρ ≈ 0.34. EDGE pressure is ρ ≈ 0.58, n=46. 2025 EDGE is ρ ≈ 0.32, n=11, p≈0.34.

This is not a separate blitz role. 76% of get-off snaps are flagged blitz, 91% of blitz snaps have a get-off, and blitz snap counts track rush snap counts at ρ ≈ 0.99. The blitz pressure link is a cleaner pass-rush subset of the same Sunday board. 2025 EDGE still does not clear. Do not replace the get-off primary. Do not freeze.

## Safety run-support companion

Run snaps are regular-season HIGH_SAFETY / BOX_SAFETY snaps with no pass result, after dropping nullified plays. Locked outcomes are tackle rate and assist rate. The locked board is nfl_position FS or SS with ≥40 run snaps, n=28.

Median first-second displacement is 1.27 yd. Displacement vs tackle rate is ρ ≈ 0.14. 2023 tackle reverses. Displacement vs assist rate is ρ ≈ −0.28, p≈0.15. Year assist signs stay negative, and no year cell clears p=0.05. After forty, size, and draft, residual ρ ≈ −0.24, n=24. After team adjustment, ρ ≈ −0.18. Do not freeze.

## Combine clocks versus DL run-snap tackle-for-loss

DL ≥40 run snaps, n=83. Sunday first-second displacement vs tackle-for-loss remains ρ ≈ 0.33. Official forty vs tackle-for-loss is ρ ≈ −0.21, n=66.

Pass-rush time-to-5 vs tackle-for-loss is ρ ≈ −0.13. 2024 is ρ ≈ 0.01. Pass-rush time-to-5 vs Sunday run-snap displacement is ρ ≈ −0.30, n=83. Body-control first-second displacement vs tackle-for-loss is ρ ≈ 0.05, and the year signs swap. Run-and-club first-second displacement vs tackle-for-loss is ρ ≈ 0.11; 2024 reverses (ρ ≈ −0.13, n=24). Club displacement vs Sunday run-snap displacement is ρ ≈ 0.35, n=79. That translation does not create a tackle-for-loss ranking. Do not freeze a Combine run-defense clock.

## WR and TE run-snap availability

WR and SLOT_WR regular-season snaps with missing `pass_result` are rare: 11 rows. That is too few for a ≥40 run board. TE-alignment run snaps with kinematics, n=538, belong mostly to Combine OL: 47 of 48 matched players have combine position OL. Combine TE, ≥40 run snaps, n=0. Do not rank receivers or tight ends from those run snaps.

## CB run-support companion

Run snaps are regular-season coverage-position snaps with no pass result, after dropping nullified plays. Locked outcomes are tackle rate and assist rate. Coverage EPA stays the CB primary.

Corners with ≥40 run snaps, n=38: median first-second displacement is 0.92 yd. Displacement vs tackle rate is ρ ≈ 0.15. 2023 tackle reverses (ρ ≈ −0.05, n=11). Displacement vs assist rate is ρ ≈ 0.36, p≈0.028. Assist IQR is 0.020. Year assist signs stay positive: 2023 ρ ≈ 0.40 n=11; 2024 ρ ≈ 0.41 n=18; 2025 ρ ≈ 0.17 n=9. None of those year cells clear p=0.05. After forty, size, and draft, residual ρ ≈ 0.46, n=33. After subtracting the team-season assist rate, ρ ≈ 0.24, p≈0.15. Named sense is mixed: Cameron Mitchell is high-displacement with assist rate 0.026, near the median 0.030, and Quinyon Mitchell is low-displacement with assist rate 0.011. Do not switch the CB primary. Do not freeze.

## Sunday DL run-snap companion

Run snaps are regular-season DL snaps with no pass result, after dropping nullified plays. Locked outcomes are tackle rate and tackle-for-loss rate. The locked movement clock is Sunday first-second displacement on those run snaps. Get-off stays the primary Sunday DL board.

DL with ≥40 run snaps, n=83: median first-second displacement is 1.26 yd, IQR 0.25 yd, and the range is 0.93–1.76 yd. That run-snap movement is smaller than the pass-rush first-second board. Displacement vs tackle rate is ρ ≈ 0.21, p≈0.060. Displacement vs tackle-for-loss rate is ρ ≈ 0.33, p≈0.002. Tackle-for-loss IQR is 0.015. After forty, weight, height, and draft, residual vs tackle-for-loss is ρ ≈ 0.30, n=66. After subtracting the team-season tackle-for-loss rate, ρ ≈ 0.19, p≈0.087.

Year tackle-for-loss signs stay positive, but 2024 is only ρ ≈ 0.10, n=25. EDGE carries the link (ρ ≈ 0.46, n=45). Interior is ρ ≈ 0.09, n=38. EDGE years stay positive: 2023 ρ ≈ 0.46 n=20; 2024 ρ ≈ 0.49 n=14; 2025 ρ ≈ 0.35 n=11. Interior tackle rate reverses. Play-level displacement vs tackle is ρ ≈ 0.03. Named sense is mixed: Will Anderson is high-displacement with tackle-for-loss rate 0.023, and Payton Page is low-displacement with tackle-for-loss rate 0.024. Do not replace the get-off board with this companion. Do not freeze.

## Forty tracking reconstruction

Onset-aligned tracking time to 40 yards vs the official forty is ρ ≈ 0.90, n=363. Median absolute error is 0.19 s, and tracking is 0.19 s slower because onset starts at the first frame ≥1 yd/s. Attempt reliability is ρ ≈ 0.87, n=225. Year links: 2023 ρ ≈ 0.93, 2024 ρ ≈ 0.85, 2025 ρ ≈ 0.95. 205 of 793 events end before 40 yards after that onset; the median shortfall is 0.25 yd. Two clips restart after onset. The 2024 miss is a clip-quality problem: 40% of 2024 forty events end short of 40 yards, versus 27% in 2023 and 10% in 2025, and 9.7% of 2024 events stay below 3 yd/s for the first 0.6 s after onset. A slow-launch cut examined after the miss lifts 2024 to ρ ≈ 0.91, n=91. That cut is not used to replace the locked reconstruction. This validates the measurement layer. It is not a new ranking.

Short-shuttle tracking does not reconstruct the official 20-yard shuttle. Median path is 15.1 yd, median x-span is 7.3 yd, and only 1 of 223 events reaches 20 yards. Onset-aligned clip time vs official shuttle is ρ ≈ 0.49, n=160, and the year links fall from 0.82 in 2023 to 0.37 in 2025. Three-cone tracking is usable but weaker than the forty: time to 20 yards vs official cone is ρ ≈ 0.73, n=148; onset-aligned clip time is ρ ≈ 0.79, n=150. Attempt reliability of the 20-yard cone clock is ρ ≈ 0.76, n=34.

## 2025 flat-wheel and short-zone coverage

`SHORT_ZONE_BREAK_FLAT_WHEEL` is a long 2025 clip with a late plant (median 6.65 s). Recovery burst vs get-off is ρ ≈ −0.17, n=11, and vs pressure is ρ ≈ −0.12. First-second short-zone displacement is the opening drop from rest, so coverage EPA is a football-sense check. DL with the 2023–2024 drill and ≥20 coverage pass snaps, n=13: first-second displacement vs coverage EPA ρ ≈ −0.47, p≈0.10. 2024 has only n=5. Do not freeze.

## DL short-zone breaks

`SHORT_ZONE_BREAKS` tracking exists for 2023–2024. 2025 renamed the drill. `SHORT_ZONE_BREAK_INSIDE` is the locked 2025 analogue because its trace keeps the break-and-recover pattern. Most 2023–2024 players have two or more attempts. First-second displacement attempt reliability is ρ ≈ 0.38, n=35.

DL ≥40, n=29: displacement vs get-off ρ ≈ −0.47; vs pressure ρ ≈ 0.44; vs forty ρ ≈ 0.03; vs Sunday first-second displacement ρ ≈ 0.52. EDGE, n=27: get-off ρ ≈ −0.45, pressure ρ ≈ 0.42. After forty, weight, height, and draft, n=24: get-off residual ρ ≈ −0.34, p≈0.11; pressure residual ρ ≈ 0.52, p≈0.009. Get-off keeps a negative sign in 2023 (ρ ≈ −0.44, n=16) and 2024 (ρ ≈ −0.50, n=13). Pressure misses 2023 (ρ ≈ 0.11) and holds in 2024 (ρ ≈ 0.69). Leave-one-out pressure rho stays between 0.39 and 0.53. Season pressure: 2023 class ρ ≈ 0.10 in 2023, 0.18 in 2024, and −0.30 in 2025. 2024 class ρ ≈ 0.65 in 2024 and 0.48 in 2025. Get-off is more stable for the 2023 class: 2024 ρ ≈ −0.55, n=13; 2025 ρ ≈ −0.72, n=13. 2025 inside, n=10: get-off ρ ≈ −0.42; pressure ρ ≈ 0.24. 2025 forward is a separate first-step clock and misses both (get-off ρ ≈ 0.06, pressure ρ ≈ −0.13, n=11). Three events start already above 2 yd/s. A gather-aligned repair, onset after the first frame below 1 yd/s, keeps get-off ρ ≈ −0.51 and pressure ρ ≈ 0.39. Gather-aligned attempt reliability is ρ ≈ 0.41, n=35. 2023 gather-aligned pressure is ρ ≈ −0.10. The 2025 inside and forward holdouts are unchanged after the same repair.

Named short-zone sense is mixed. Chop Robinson is high-displacement and high-pressure. Byron Young is low-displacement and still high-pressure. Displacement IQR is only 0.23 yd. Three players sit beyond |z|=2. Removing those three after seeing the board drops gather-aligned pressure to ρ ≈ 0.29, n=26, p≈0.15. That cut is a sensitivity check, not a freeze rule.

Football sense, SKILL_DRILLS_DL, n=105: 96% of clips start below 1 yd/s. Median onset is 0.6 s. First-second displacement is the opening drop: y falls by a median 2.37 yd, 95% of clips drop at least 1 yd in that window, and every clip reaches its deepest y after the first second. Median onset time-to-5 is 1.1 s. 2023–2024 traces then split: 33% return at least 3 yd after the deepest y, and 67% stay one-way. No player returns on every attempt; 31 of 36 players mix the two paths. 2023 return share is 29%; 2024 is 37%. The locked 2025 INSIDE analogue always returns, median deepest y is 2.0 s, and median onset time-to-5 is 2.95 s. 2025 FORWARD is always one-way, median onset time-to-5 is 1.4 s. First-second displacement is similar on both 2025 drills (3.07 and 3.08 yd). Do not switch the locked analogue after seeing the holdout. Do not freeze.

## Official stopwatch baselines

Locked boards:

- OL ≥40 pass-block snaps, n=73: official forty vs sack ρ ≈ −0.25, n=59, p≈0.061. 2024 reverses (ρ ≈ 0.10, n=21). Shuttle and three-cone do not rank OL sack or pressure. Wave burst vs sack remains ρ ≈ −0.41 and is nearly independent of forty.
- DL ≥40 rush snaps, n=85: official forty vs get-off ρ ≈ 0.71, n=69, and every class keeps that sign. Forty vs pressure ρ ≈ −0.48, n=69; 2025 is ρ ≈ −0.10, n=18. Three-cone vs pressure is ρ ≈ −0.65, n=31.
- CB ≥40 coverage pass snaps, n=41: official forty vs coverage EPA ρ ≈ 0.16, n=36. The stopwatch does not rank the CB board.

A Combine tracking claim has to beat these stopwatches. The DL forty already ranks get-off. The OL and CB stopwatches leave more room, and those tracking clocks are still unfrozen.

## Sunday DL score-state and calendar holdouts

Career ≥40 rush snaps stays the primary. Close games, absolute margin ≤8 and ≥20 snaps, n=83: displacement vs get-off ρ ≈ −0.86. Blowouts, absolute margin ≥17 and ≥15 snaps, n=70: ρ ≈ −0.88. First quarter, ≥10 snaps, n=78: ρ ≈ −0.83. Fourth quarter, ≥10 snaps, n=85: ρ ≈ −0.91. Weeks 1–9, ≥20 snaps, n=79: ρ ≈ −0.90. Weeks 10–18, ≥20 snaps, n=77: ρ ≈ −0.88. Every class keeps the negative sign on these splits. The get-off measurement board is not a close-game or late-season artifact.

## Leftover drill census

`WAVE_DRILL`, `SHUFFLE_SPRINT_AND_COD_DRILL`, and `FOUR_BAG_SHUFFLE_DRILL` are 2023 DL samples of 3–4 players. Do not rank. TE hook, in, corner, wheel, flat, and end-zone fade boards stay too small after the earlier target cuts. Do not rank TEs from those drills.

## Sunday DL context holdouts

Career ≥40 rush snaps stays the primary, n=85. After subtracting the opponent-season mean get-off of the offense faced, displacement vs adjusted get-off is ρ ≈ −0.89. Year signs stay negative: 2023 ρ ≈ −0.95 n=31; 2024 ρ ≈ −0.85 n=25; 2025 ρ ≈ −0.83 n=29. EDGE is ρ ≈ −0.82, n=48. Interior is ρ ≈ −0.75, n=37.

Rookie-season boards, ≥20 rush snaps in the draft year, n=75: same-season displacement vs get-off is ρ ≈ −0.88. Career displacement vs rookie get-off is ρ ≈ −0.86. Rookie year signs stay near −0.85 to −0.87.

Early downs 1–2, ≥20 snaps, n=85: displacement vs get-off ρ ≈ −0.87. Passing downs 3–4, ≥20 snaps, n=64: ρ ≈ −0.90. Every class keeps the negative sign on both down splits. These checks keep the get-off measurement board intact. They do not create a Combine ranking.

## Team-adjusted remaining boards

Sunday DL ≥40, n=85: first-second displacement vs team-adjusted get-off is ρ ≈ −0.74. Year signs stay negative: 2023 ρ ≈ −0.71 n=31; 2024 ρ ≈ −0.65 n=25; 2025 ρ ≈ −0.79 n=29. Team scheme does not erase the get-off measurement check.

OL wave ≥40, n=73: burst vs team-adjusted pressure is ρ ≈ −0.21, p≈0.069. 2023 is ρ ≈ −0.11 and 2025 reverses (ρ ≈ 0.01). Sack stays the OL primary, and the team-adjusted sack miss already stands.

CB 45-degree ≥40, n=41: time-to-5 vs team-adjusted EPA is ρ ≈ −0.38, p≈0.013. The locked 2023 raw miss remains ρ ≈ −0.06. Do not rescue 2023 with team adjustment.

BODY_CONTROL DL ≥40 with the drill, n=81: displacement vs pressure remains ρ ≈ 0.31. Leave-one-player rho stays between 0.28 and 0.34. Team-adjusted pressure is ρ ≈ 0.27, p≈0.014. 2025 team-adjusted pressure is ρ ≈ 0.13, n=28. EDGE remains ρ ≈ 0.08, n=44. Do not freeze.

CB 90 ≥40, n=41: time-to-5 vs team-adjusted EPA is ρ ≈ −0.37, p≈0.016. 2023 reverses after team adjustment (ρ ≈ 0.16, n=12). Season splits still fail. Do not freeze.

## Sunday OL, WR, and CB holdouts

OL ≥40 pass-block snaps, n=73. Sunday first-second displacement vs sack remains ρ ≈ 0.29, and vs pressure ρ ≈ 0.32. Displacement IQR is 0.34 yd. Median speed at snap is 0.20 yd/s. Play-level displacement vs sack is ρ ≈ 0.02, n=48,302. After forty, sack residual is ρ ≈ 0.26, n=59. After forty, weight, height, and draft, ρ ≈ 0.19, p≈0.16. After subtracting the team-season sack rate, ρ ≈ 0.10, p≈0.38. Leave-one-player sack rho stays between 0.26 and 0.34. Year sack signs: 2023 ρ ≈ 0.59 n=24; 2024 ρ ≈ 0.38 n=27; 2025 ρ ≈ −0.01 n=22. Tackles carry the link (ρ ≈ 0.42, n=30). Guards reverse (ρ ≈ −0.21, n=32). Centers reverse (ρ ≈ −0.10, n=11). Same-season ≥20 snap boards, n=128: ρ ≈ 0.24. NFL-season 2025 is ρ ≈ 0.15, n=64. Named sense is mixed: Armand Membou and J.C. Latham are high-displacement with sack rates 0.020 and 0.017, and Christian Haynes is low-displacement with sack rate 0.009. Complete-forty OL, n=59: leftover sack after forty remains ρ ≈ 0.26. After forty and tackle/guard, leftover sack is ρ ≈ 0.17, p≈0.21. Year leftovers: 2023 ρ ≈ 0.46 n=20; 2024 ρ ≈ 0.48 n=21; 2025 reverses ρ ≈ −0.07 n=18. Tackle leftover is ρ ≈ 0.46, n=24. Guard leftover is ρ ≈ 0.05, n=25. Combine wave burst vs leftover Sunday displacement after forty is ρ ≈ −0.16, n=59. Do not treat Sunday OL displacement as a set skill.

WR targets ≥20, n=59. Displacement vs separation remains ρ ≈ 0.43. After cushion, ρ ≈ 0.30. After forty, ρ ≈ 0.44, n=54. After forty, weight, height, and draft, ρ ≈ 0.44. After cushion and forty, ρ ≈ 0.34, n=54. Leave-one-player rho stays between 0.40 and 0.48. 2024 remains ρ ≈ 0.21, n=18. Outside receivers ρ ≈ 0.40, n=44. Slot-share ≥0.5 is ρ ≈ 0.44, n=15, p≈0.10. Same-season ≥10 targets, n=121: ρ ≈ 0.30. NFL-season links: 2023 ρ ≈ 0.24 n=26; 2024 ρ ≈ 0.19 n=41; 2025 ρ ≈ 0.52 n=54. Named sense is mixed: Rashee Rice is low-displacement with mean separation 4.26. Complete-forty WR, n=54: leftover separation after cushion and forty is ρ ≈ 0.34, p≈0.013. Year leftovers fail: 2023 ρ ≈ 0.13 n=23; 2024 reverses ρ ≈ −0.14 n=18; 2025 ρ ≈ 0.55 n=13. Outside leftover is ρ ≈ 0.36, n=40. Slot leftover is ρ ≈ 0.15, n=14. The board stays partly an alignment trait. Do not freeze.

CB ≥40 coverage pass snaps, n=41. Displacement vs coverage EPA remains ρ ≈ 0.31. After forty, ρ ≈ 0.32, n=36. After forty, weight, height, and draft, ρ ≈ 0.23, p≈0.17. Leave-one-player rho stays between 0.26 and 0.38. 2023 remains ρ ≈ 0.10, n=12. Outside corners ρ ≈ 0.40, n=32. Slot-share ≥0.5 is ρ ≈ 0.28, n=9. The 2024 NFL-season link is ρ ≈ 0.04, n=29. Named sense is mixed: Dorian Strong is high-displacement with coverage EPA 0.26, and Quinyon Mitchell is low-displacement with coverage EPA −0.12. Complete-forty CB, n=36: leftover EPA after forty is ρ ≈ 0.32, p≈0.055. Year leftovers stay positive and none clear p=0.05: 2023 ρ ≈ 0.16 n=12; 2024 ρ ≈ 0.38 n=14; 2025 ρ ≈ 0.54 n=10. Outside leftover is ρ ≈ 0.37, n=29. Slot leftover is n=7 and is not ranked. Sunday movement is not a 2023 CB ranking. Do not freeze.

## Sunday scout boards

Role-filtered Sunday first-second displacement:

- DL ≥40 rush snaps, n=85: vs get-off ρ ≈ −0.89; vs pressure ρ ≈ 0.55. Get-off holds in every class (2023 −0.94, 2024 −0.84, 2025 −0.85). Pressure also holds pooled (2023 0.62, 2024 0.63, 2025 0.40).
- Inside position, get-off still holds: EDGE n=48 ρ ≈ −0.84; interior n=37 ρ ≈ −0.77, and every interior class keeps the negative sign. Pressure is weaker inside position: EDGE ρ ≈ 0.47, with 2025 EDGE ρ ≈ 0.16 n=12; interior ρ ≈ 0.28, p≈0.09.
- Named sense: Chop Robinson and Will Anderson sit at the fast end with get-off near 0.84 s. Nose tackles Keondre Coburn and P.J. Mustipher sit at the slow end with get-off above 1.19 s.
- OL ≥40, n=73: vs sack ρ ≈ 0.29; vs pressure ρ ≈ 0.32. More early movement tracks worse protection. 2025 sack reverses (ρ ≈ −0.01, n=22).
- CB ≥40, n=41: vs coverage EPA ρ ≈ 0.31. 2023 is ρ ≈ 0.10, n=12. Sunday movement is not a 2023 CB ranking.
- WR targets ≥20, n=59: first-second displacement vs mean separation ρ ≈ 0.43. Year signs stay positive: 2023 ρ ≈ 0.39, 2024 ρ ≈ 0.21, 2025 ρ ≈ 0.60. Peak speed vs separation is ρ ≈ −0.12.

Sunday WR displacement tracks cushion (ρ ≈ 0.54) and cushion tracks separation (ρ ≈ 0.58). After cushion, displacement vs separation is ρ ≈ 0.30, n=59, p≈0.022. Play-level displacement vs separation is only ρ ≈ 0.06, n=33,145. The WR board is partly an alignment trait.

Sunday first-second displacement vs get-off is partly a measurement check, because get-off is itself a first-movement clock. Pressure is the less tautological outcome. After get-off, Sunday displacement vs pressure is ρ ≈ 0.28, n=85, p≈0.010. After forty and get-off, ρ ≈ 0.24, n=69, p≈0.043. EDGE residual after get-off is ρ ≈ 0.30, n=48. The 2025 EDGE raw pressure link is still ρ ≈ 0.16, n=12.

Sunday DL get-off is the board a scout can use today, including inside EDGE and interior. Sunday DL pressure survives a pooled residual check and fails the 2025 EDGE check. Sunday OL displacement is a distress signal, fails the 2025 sack check, and fades after team adjustment. Sunday WR displacement stays unfrozen after the cushion check and the 2024 miss. Sunday CB displacement fails 2023 and the 2024 season check. OL wave named checks are mixed: Zach Frazier is high-burst and low-sack, and Tate Ratledge is low-burst and low-sack.

## Sunday DL leftover get-off after forty

Complete-forty DL ≥40, n=69. Official forty vs get-off remains ρ ≈ 0.71. Inside position the forty is weaker: EDGE ρ ≈ 0.48 n=38; interior ρ ≈ 0.54 n=31. After forty, Sunday displacement vs get-off remains ρ ≈ −0.82. After forty and EDGE/interior, residual ρ ≈ −0.84. Year residuals after forty and position stay negative: 2023 ρ ≈ −0.82 n=27; 2024 ρ ≈ −0.85 n=24; 2025 ρ ≈ −0.71 n=18. Leave-one-player leftover residual stays between −0.87 and −0.83.

Named leftovers are ranked inside position, because a pooled slow-forty leftover list is mostly interior players. EDGE median forty is 4.665 s. Isaiah McGuire ran 4.76 and gets off in 0.90 s, Sunday displacement 2.17 yd. Tyrus Wheat ran 4.65 and gets off in 1.13 s, displacement 1.69 yd. Interior median forty is 5.09 s. Zeek Biggers ran 5.14 and gets off in 0.99 s, displacement 1.97 yd. Byron Murphy ran 4.87 and gets off in 1.15 s. Football sense is mixed on pressure: Kyle Kennard is leftover-fast EDGE get-off with pressure rate 0.020, and Byron Young is leftover-slow EDGE get-off with pressure rate 0.109. Nesta Jade Silvera is leftover-fast interior get-off with Sunday displacement 1.46 yd, so the Sunday movement board does not confirm every leftover. Combine pass-rush time-to-5 vs leftover get-off after forty and position is ρ ≈ −0.12, n=69. Hoop time-to-5 is ρ ≈ 0.27, n=62. After subtracting the team-season mean get-off, Sunday displacement vs team-adjusted get-off remains ρ ≈ −0.74, n=85. After forty and position, residual vs team-adjusted leftover get-off is ρ ≈ −0.53, n=69. Year signs stay negative: 2023 ρ ≈ −0.48 n=27; 2024 ρ ≈ −0.41 n=24; 2025 ρ ≈ −0.70 n=18. Named leftovers move after team adjustment: Isaiah McGuire and Tyrus Wheat leave the top lists, while Kyle Kennard and Javon Solomon become leftover-fast EDGE names. Zeek Biggers stays leftover-fast interior. After subtracting the opponent-season mean get-off of the offense faced, leftover residual after forty and position is ρ ≈ −0.78, n=69. Year signs stay negative: 2023 ρ ≈ −0.81 n=27; 2024 ρ ≈ −0.75 n=24; 2025 ρ ≈ −0.75 n=18. Opponent-adjusted named leftovers stay closer to the raw board: McGuire, Wheat, Biggers, and Murphy remain. After forty, EDGE/interior, and Combine weight, leftover residual is ρ ≈ −0.82, n=69. After those controls plus height, ρ ≈ −0.83. Rookie-season boards with a forty, n=59: same-season displacement vs get-off after forty and position is ρ ≈ −0.81. Rookie year signs stay negative: 2023 ρ ≈ −0.83 n=20; 2024 ρ ≈ −0.80 n=21; 2025 ρ ≈ −0.71 n=18. After forty and position, leftover pressure is ρ ≈ 0.33, n=69. After forty, position, and get-off, leftover pressure is ρ ≈ 0.22, p≈0.075. Year leftover pressure signs stay positive, and 2025 is ρ ≈ 0.03, n=18. EDGE leftover pressure after forty is ρ ≈ 0.46, n=38. Interior leftover pressure after forty is ρ ≈ 0.31, n=31, p≈0.09. Do not treat leftover get-off as a pressure ranking. Companion leftover boards stay inside the career ≥40 set. Early downs leftover after forty and position is ρ ≈ −0.76, n=69. Passing downs ρ ≈ −0.89, n=49. Close games ρ ≈ −0.83, n=67. Blowouts ρ ≈ −0.77, n=56. First quarter ρ ≈ −0.79, n=62. Fourth quarter ρ ≈ −0.86, n=69. Weeks 1–9 ρ ≈ −0.83, n=64. Weeks 10–18 ρ ≈ −0.86, n=62. Every class keeps the negative sign on these splits.

Locked Combine DL clocks vs leftover get-off after forty and position, complete-forty board: pass-rush time-to-5 ρ ≈ −0.12 n=69; pass-rush burst ρ ≈ −0.02 n=69; hoop burst ρ ≈ 0.01 n=63; run-and-club time-to-5 ρ ≈ 0.14 n=59; BODY_CONTROL first-second displacement ρ ≈ −0.10 n=66; SHORT_ZONE_BREAKS first-second displacement ρ ≈ −0.32 n=27, p≈0.11, with no 2025 sample. Hoop time-to-5 vs leftover get-off is ρ ≈ 0.27 n=62, p≈0.03, and after forty and position ρ ≈ 0.31. Year leftover hoop signs stay positive, but 2023 is ρ ≈ 0.15 and 2025 is ρ ≈ 0.18; 2024 carries the hit (ρ ≈ 0.49 n=22). Hoop remains a late-finish clock. Thomas Incoom is the hoop leftover outlier at 2.4 s; dropping him as a sensitivity leaves leftover rho ≈ 0.26, n=61. Do not drop him from the locked board. Do not switch to hoop after seeing this leftover board. Do not freeze a Combine ranking from leftover get-off.

## Next work

1. Keep reporting the pooled OL career and rookie sack links, and state that tackle rookies do not carry that ranking. Career leave-one-player stays negative. Team-adjusted sack is ρ ≈ −0.19 and does not clear. Center leave-one can reach zero.
2. Keep pass-pro time-to-2 unfrozen. In 62% of events the clock waits for a later shuffle cycle after speed drops below 1 yd/s. Do not use PASS_RUSH_DROP brake while attempt reliability is zero. BODY_CONTROL, FOUR_BAG, long-pull, and RUN_AND_CLUB peaks or time-to-5 clocks are late finishes, not first steps.
3. Treat the 2024 CB career link as year-2. Do not rescue 2023 with a different clock. The 45-degree time-to-5 clock is stem acceleration; the later break clocks do not rank coverage EPA.
4. Keep BODY_CONTROL displacement vs pressure unfrozen. The pooled increment is interior-led and 2025 fails. Sunday translation exists and still does not create a 2025 ranking.
5. Keep long-pull time-to-5 vs pressure unfrozen. 2025 carries the pooled hit, and sack does not follow.
6. Keep DL short-zone displacement unfrozen. Pressure residual holds, 2023 pressure misses, the 2025 inside analogue is n=10 with a weak pressure link, and the pressure link weakens after the |z|>2 sensitivity check. Coverage EPA is a thin football-sense check (n=13). 2023–2024 traces mix one-way and return paths; 31 of 36 players mix both. Do not switch the locked 2025 INSIDE analogue after seeing outcomes.
7. Remaining WR/TE routes, the 2025 flat-wheel clock, and DL back-pedal clocks do not create a freeze. Interior front-start early peak stays unfrozen after the 2025 miss. 2025 clips rarely reach 5 yd/s in the first 4 seconds, so that year is a different speed pattern. PASS_RUSH_DRILL time-to-5 is a real rush clock and still fails EDGE, 2024, reliability, and the residual after forty. WR stem clocks and slot-strike year mix do not create a freeze. Post-corner time-to-5 is stem acceleration, the clock IQR is one tracking frame, and 2025 right-route stems are diagonal. Slot-sail time-to-5 is diagonal stem acceleration with a one-frame IQR. Red-zone fade time-to-5 is continuous diagonal acceleration, and 2023 does not keep the separation sign. TE route samples stay too small to rank.
8. Keep stopwatch baselines in the writeup. A tracking claim has to beat forty, and DL get-off is already a forty ranking. After forty and position, Sunday displacement still ranks leftover get-off. Rank named leftovers inside EDGE and interior. Do not treat leftover get-off as a pressure ranking.
9. Keep Sunday DL first-second displacement as the usable get-off and pressure board. After forty it still ranks get-off, leave-one-player stays tight, the 0.8 s and 1.2 s windows keep the locked sign, team-adjusted get-off stays ρ ≈ −0.74 in every class, and opponent, rookie-season, down, score-state, quarter, and week splits keep the same sign. The run-snap tackle-for-loss companion is EDGE-led, rare, and weaker after team adjustment. Sunday OL displacement fails 2025, guards, and team adjustment. Sunday WR displacement stays unfrozen after the 2024 miss. Sunday CB displacement fails 2023 and the 2024 season check. Do not treat the OL run-success companion as a player ranking after the team-adjustment miss.
10. Keep CB 90 time-to-5 as the locked primary. The onset-aligned break clock explains that primary and still fails 2023 rookie and 2024 season checks. Man and zone EPA splits do not repair that failure. Do not switch clocks after seeing outcomes.
11. Freeze the writeup only after a holdout that survives year, detector, leave-one-player, position, and football-sense checks.
