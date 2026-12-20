# What Combine tracking can rank, and what it cannot

**Unfrozen working draft. Not a submission.** No Combine metric is frozen.

The stopwatch records that a Combine drill happened. Tracking records how the athlete moved: first-step burst, plant, redirection, and finish. This project asks whether 10 Hz Combine traces add a regular-season ranking after the official forty, size, and draft slot. The current answer is mixed. Sunday EDGE and DL tracking validates the measurement layer. Several Combine clocks look useful in pooled samples, then fail year, position, reliability, or football-sense checks.

The evaluation rule is the product. A clock is locked from drill structure before the outcome link. Freeze requires year, detector, leave-one-player, position, and football-sense survival. A reconstructed forty is a measurement check. A late finish is not a first step. A stem sprint is not a break.

A scout can use three things today: a measurement audit of Combine tracking, a Sunday DL first-second get-off board that still ranks leftover get-off after the forty, and a holdout rule that keeps a pooled Combine hit from becoming a ranking.

## Data rules

Combine `dis` is metres. Game `dis` is yards. Path length is rebuilt from `x`/`y`. Acceleration is unsigned, so braking comes from signed speed change. `dir` is masked below about 1.5 yd/s. Outcomes use regular-season snaps only. The sample is 510 prospects from the 2023–2025 Combines.

Onset-aligned tracking time to 40 yards reconstructs the official forty at ρ ≈ 0.90, n=363. Median absolute error is 0.19 s. Tracking is slower because the clock starts at the first frame ≥1 yd/s. 205 of 793 forty clips end before 40 yards after that onset. Three-cone time to 20 yards tracks the official cone at ρ ≈ 0.73, n=148. Short-shuttle clips do not cover the official 20-yard path: median span is 7.3 yd, and only 1 of 223 events reaches 20 yards. A reconstructed stopwatch is still the official time.

![Tracking reconstructs the official forty](../figures/forty_tracking_reconstruction.png)

## Sunday DL tracking is the validation layer

EDGE players with at least 40 rush snaps, n=48: first-second displacement vs official get-off is ρ ≈ −0.84, and vs quick pressure is ρ ≈ 0.48. EDGE get-off holds in every class: 2023 ρ ≈ −0.92, 2024 ρ ≈ −0.76, 2025 ρ ≈ −0.73.

DL with at least 40 rush snaps, n=85: Sunday first-second displacement vs get-off is ρ ≈ −0.89 and vs pressure is ρ ≈ 0.55. Get-off holds inside EDGE (ρ ≈ −0.84, n=48) and interior (ρ ≈ −0.77, n=37). Pressure is weaker inside position, and 2025 EDGE is ρ ≈ 0.16, n=12. Play-level displacement vs get-off is ρ ≈ −0.77, n=33,051. Play-level displacement vs pressure is only ρ ≈ 0.13. Get-off is itself a first-movement clock, so that link is partly a measurement check. Pressure is the less tautological outcome.

![Sunday DL first-second displacement vs get-off and pressure](../figures/sunday_dl_first_second.png)

The official forty already ranks DL get-off at ρ ≈ 0.71, n=69, and keeps that sign in every class. Inside position the forty is weaker: EDGE ρ ≈ 0.48, n=38; interior ρ ≈ 0.54, n=31. After forty, Sunday displacement still ranks get-off at ρ ≈ −0.82. After forty and EDGE/interior, residual ρ ≈ −0.84, n=69. Year residuals after forty and position stay negative: 2023 −0.82 n=27, 2024 −0.85 n=24, 2025 −0.71 n=18. Leave-one-player leftover residual stays between −0.87 and −0.83. Raw leave-one get-off rho stays between −0.90 and −0.89. Team-adjusted get-off is ρ ≈ −0.74. Opponent-adjusted get-off is ρ ≈ −0.89. Close-game, blowout, first-quarter, fourth-quarter, early-season, and late-season splits keep the same sign. Window companions at 0.8 s and 1.2 s correlate with the locked 1.0 s clock at ρ ≈ 0.98 and 0.99 and keep the get-off sign. Displacement IQR is 0.35 yd. Median speed at snap is 0.23 yd/s, so the locked window starts near rest.

![Sunday DL leftover get-off after the official forty](../figures/sunday_dl_forty_residual.png)

Named leftovers are ranked inside position. EDGE median forty is 4.67 s. Isaiah McGuire ran 4.76 and still gets off in 0.90 s, with Sunday displacement 2.17 yd. Tyrus Wheat ran 4.65 and gets off in 1.13 s, with displacement 1.69 yd. Interior median forty is 5.09 s. Zeek Biggers ran 5.14 and gets off in 0.99 s, with displacement 1.97 yd. Byron Murphy ran 4.87 and gets off in 1.15 s. Those leftovers are a get-off board. They are not a pressure ranking: Kyle Kennard is a leftover-fast EDGE get-off with pressure rate 0.020, and Byron Young is a leftover-slow EDGE get-off with pressure rate 0.109. After forty and position, leftover pressure is ρ ≈ 0.33, n=69, and 2025 leftover pressure is ρ ≈ 0.03, n=18. After team-season get-off adjustment, residual leftover get-off after forty and position is ρ ≈ −0.53, n=69, and every class keeps the negative sign. Named leftovers move: McGuire and Wheat leave the top lists, while Kennard and Javon Solomon become leftover-fast EDGE names. Opponent adjustment is stabler: leftover residual after forty and position is ρ ≈ −0.78, n=69, every class keeps the sign, and McGuire, Wheat, Biggers, and Murphy remain. After forty, position, and weight, leftover residual is ρ ≈ −0.82. Rookie-season leftover get-off after forty and position is ρ ≈ −0.81, n=59. Down, score-state, quarter, and week leftover residuals stay between −0.89 and −0.76. Locked Combine DL clocks do not recover that leftover: pass-rush time-to-5 is ρ ≈ −0.12, n=69, and body-control displacement is ρ ≈ −0.10, n=66. Hoop time-to-5 is ρ ≈ 0.27, n=62; 2023 and 2025 miss, and the hoop drill is still a late finish. Thomas Incoom remains the known hoop outlier.

![Sunday leftover get-off versus locked Combine DL clocks](../figures/combine_leftover_get_off.png)

Do not freeze a Combine ranking from this Sunday board.

## Combine clocks that stay unfrozen

A pooled Combine hit is not a ranking. The holdout scoreboard is the year check for six locked clocks. Every row keeps a pooled sign. No row keeps a year-stable ranking that also survives position, detector, and football-sense checks.

![Unfrozen Combine clocks and draft-class holdouts](../figures/holdout_scoreboard.png)

### OL wave plant-burst

`FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE` is a slide-shuffle, then a late finish sprint. Peak speed is always in the last 2 seconds. Median time-to-5 is 13.3 s. The useful quantity is not finish speed. `burst_1s` starts from a near-stop (median 0.42 yd/s), and 96% of those bursts happen before the finish sprint.

OL with at least 40 pass-block snaps, n=73: burst vs sack rate ρ ≈ −0.41. Burst vs official forty is near zero. Residual burst vs sack after forty, weight, and draft is ρ ≈ −0.36, n=54. Career tackles carry the sack link (ρ ≈ −0.41, n=30). Guards do not clear p=0.05. The 2025 class is ρ ≈ −0.29, n=22. The season-split board shows the same players across NFL seasons: 2023 draftees keep a negative sack sign, while the 2024 class fades from ρ ≈ −0.43 in 2024 to ρ ≈ −0.12 in 2025. Year-by-position signs swap: 2024 tackles are near zero, and 2025 guards are near zero. After team-season sack adjustment, ρ ≈ −0.19, p≈0.11. Leave-one-player sack rho stays between −0.46 and −0.40. Detector windows at 0.8 s, 1.0 s, and 1.2 s keep a negative sack sign; 2025 stays short of p=0.05 on every window. The wave drill has one attempt per player, so reliability is unknown. Named sense stays mixed: Zach Frazier is high-burst and low-sack, and Tate Ratledge is low-burst and low-sack. Sunday OL first-second displacement is a distress signal, and Combine wave burst does not translate to that Sunday quantity.

![OL wave burst links by draft class and NFL season](../figures/ol_season_split_links.png)

Pass-pro mirror time-to-2 vs career sack is ρ ≈ −0.23, n=73. In 62% of events, speed falls back below 1 yd/s before the first 2 yd/s frame, so the clock waits for a later shuffle cycle. The sack link appears only in the 2025 NFL season. PASS_RUSH_DROP brake reliability is ρ ≈ 0.00 and is withdrawn. Fold-pull clocks do not rank pass-block outcomes.

### CB clocks

CB 45-degree time-to-5 is an early event (median 2.0 s). It is a straight-stem clock: 99.6% of events reach 5 yd/s before the 1.0-yard y-break, and the y-break arrives 2.1 s later. Pooled time-to-5 vs coverage EPA is ρ ≈ −0.53, n=41. 2023 is ρ ≈ −0.06. 2023 attempt reliability is ρ ≈ −0.30. The later y-break is more reliable and does not rank coverage EPA (ρ ≈ 0.09). The 2024 class career link is a year-2 result: 2024-season EPA ρ ≈ −0.01, n=17; 2025-season EPA ρ ≈ −0.69, n=17.

![2024 CB class career link is a year-2 result](../figures/cb_2024_season_split.png)

LINE time-to-5 tracks career EPA at ρ ≈ −0.46, n=40, and is the same stem-acceleration family. 2023 still misses. The 90-degree break clock keeps a negative career sign in every class, including 2023 (ρ ≈ −0.43, n=12). Complete cases, n=36: residual after forty, size, and draft ρ ≈ −0.45. Every event reaches 5 yd/s after the 1.0-yard y-break. Time-to-5 tracks break time at ρ ≈ 0.91. The career link lives in when the corner leaves the stem. Season splits still fail: 2023 rookies reverse and 2024 rookies are near zero. Named sense stays mixed: Quinyon Mitchell is fast-break and negative-EPA. Do not switch the locked 90-degree primary after seeing these outcomes.

### Remaining position drills

Combine EDGE hoop and pass-rush features do not currently beat forty, weight, and draft slot. Hoop time-to-5 is a late-finish threshold. Thomas Incoom is the only DL who reaches 5 yd/s in the first 4 seconds of the hoop drill. Pass-rush time-to-5 is a real curved rush clock (median 1.9 s) and still fails EDGE, 2024, reliability, and the residual after forty.

DL body-control first-second displacement vs pressure keeps a pooled residual ρ ≈ 0.25, n=66. EDGE does not carry that link (ρ ≈ 0.08, n=44). Interior 2025 reverses. Long-pull time-to-5 vs pressure is ρ ≈ −0.29, n=60; 2025 carries the hit, and sack is near zero. Interior front-start early peak vs pressure is ρ ≈ 0.52, n=36, and fails 2025. DL short-zone first-second displacement vs pressure keeps a residual ρ ≈ 0.52, n=24. Attempt reliability is only ρ ≈ 0.38, 2023 pressure misses, and 2023–2024 traces mix one-way and return paths. WR gauntlet peak speed repeats and still does not rank separation. Remaining WR stem clocks, TE samples, and leftover 2023 DL drills of 3–4 players do not produce a ranking. Safeties do not show the CB pedal link.

## What a scout can use today

Use Sunday DL first-second displacement as a get-off measurement check, including inside EDGE and interior, and including leftover get-off after the forty. Chop Robinson and Will Anderson sit at the fast end with get-off near 0.84 s. Keondre Coburn and P.J. Mustipher sit at the slow end with get-off above 1.19 s. Do not treat the pooled Sunday pressure link as a 2025 EDGE ranking. After get-off, Sunday displacement still ranks pressure at ρ ≈ 0.28, n=85.

OL forty vs sack is weaker (ρ ≈ −0.25, n=59) and 2024 reverses. CB forty vs coverage EPA is ρ ≈ 0.16, n=36. Sunday OL first-second displacement tracks distress and fails the 2025 sack check. Sunday WR first-second displacement vs separation is ρ ≈ 0.43, n=59; that board tracks cushion, and the play-level link is tiny. Sunday CB displacement vs coverage EPA is ρ ≈ 0.31, n=41, and 2023 is ρ ≈ 0.10.

Development cue: a Combine clock has to match the named drill task. Watch the plant, the stem, and the finish as separate events. A late finish, a stem sprint, or a reconstructed forty is not a first-step or break ranking. Hidden-talent and bust-risk names on the leftover get-off board still need a pressure and role check before a club treats them as draft grades.

## Limits and next work

Keep sack rate as the OL primary and report the tackle/guard and team-adjusted failures. Keep CB 90 time-to-5 as the locked primary. Freeze only after a holdout survives year, detector, leave-one-player, position, and football-sense checks.

Public notebook: https://www.kaggle.com/code/mlhzer/nfl-big-data-bowl-2027-public-notebook
