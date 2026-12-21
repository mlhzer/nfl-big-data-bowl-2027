# Match the Clock to the Drill: Residual DL Get-Off After Forty

The Combine stopwatch records that a drill happened. Tracking records the movement inside it: a plant, a stem sprint, a first step, or a late finish. Scouts already have forty, size, and draft slot. This submission asks whether 10 Hz Combine traces add a regular-season ranking after those inputs. It also asks where Sunday tracking still finds get-off the forty does not finish.

Monday board: take Combine DL with at least 40 regular-season rush snaps and a complete forty. Rank residual get-off inside EDGE and interior. Hidden-talent names are McGuire and Biggers. Forty-risk names are Wheat and Murphy. Inspect pressure and role before any grade. Get-off is partly the same first-movement quantity as first-second displacement.

A club can use three products this spring. First, a measurement audit that stops a reconstructed forty, a stem sprint, or a late finish from being treated as a new trait. Second, a Sunday defensive-line get-off board that still ranks residual get-off after the forty, with named residuals inside EDGE and interior. Third, a year-and-position holdout that keeps a pooled Combine hit from becoming a draft ranking.

## How the traces were used

Combine `dis` is metres. Game `dis` is yards. Path length is rebuilt from `x`/`y`. Acceleration is unsigned, so braking comes from signed speed change. Direction is masked below about 1.5 yd/s. Outcomes use regular-season snaps only. The sample is 510 prospects from the 2023–2025 Combines.

A clock is taken from the drill before the outcome link. On the OL five-yard wave, peak speed always arrives in the last 2 seconds, so finish speed is the wrong quantity. The useful quantity is a one-second burst from a near-stop. On the CB 45-degree reaction, 99.6% of events reach 5 yd/s before the 1.0-yard y-break, so time-to-5 is stem acceleration. On the CB 90-degree break, every event reaches 5 yd/s after that y-break, so time-to-5 is delayed break timing. On the DL hoop drill, 5 yd/s is a late finish after setup. The shaded band on the traces below is the last 2 seconds of each typical clip.

![Typical Combine speed traces show which movement each clock measures](https://cdn.jsdelivr.net/gh/mlhzer/nfl-big-data-bowl-2027@10010ec/figures/drill_task_traces.png)

## The reconstructed forty is still the forty

Onset-aligned tracking time to 40 yards reconstructs the official forty at ρ ≈ 0.90, n=363. Median absolute error is 0.19 s. Tracking is slower because the clock starts at the first frame at or above 1 yd/s. 205 of 793 forty clips end before 40 yards after that onset. Three-cone time to 20 yards tracks the official cone at ρ ≈ 0.73, n=148. Short-shuttle clips do not cover the official 20-yard path: median x-span is 7.3 yd, median onset-aligned path is 15.1 yd, and only 1 of 223 events reaches 20 yards. A reconstructed stopwatch is still the official time. It is not a new ranking.

![Tracking reconstructs the official forty](https://cdn.jsdelivr.net/gh/mlhzer/nfl-big-data-bowl-2027@10010ec/figures/forty_tracking_reconstruction.png)

## Sunday DL tracking is the validation layer

The official forty already ranks DL get-off at ρ ≈ 0.71, n=69, and keeps that sign in every class. Inside position the forty is weaker: EDGE ρ ≈ 0.48, n=38; interior ρ ≈ 0.54, n=31. Any Combine or Sunday claim has to beat that stopwatch.

EDGE players with at least 40 rush snaps, n=48: first-second displacement vs official get-off is ρ ≈ −0.84, and vs quick pressure is ρ ≈ 0.48. Quick pressure is the official `quick_pressure` flag. EDGE get-off holds in every class: 2023 ρ ≈ −0.92, 2024 ρ ≈ −0.76, 2025 ρ ≈ −0.73.

DL with at least 40 rush snaps, n=85: Sunday first-second displacement vs get-off is ρ ≈ −0.89 and vs pressure is ρ ≈ 0.55. Get-off holds inside EDGE (ρ ≈ −0.84, n=48) and interior (ρ ≈ −0.77, n=37). Pressure is weaker inside position, and 2025 EDGE is ρ ≈ 0.16, n=12. Play-level displacement vs get-off is ρ ≈ −0.77, n=33,051. Play-level displacement vs pressure is only ρ ≈ 0.13. Get-off is itself a first-movement clock, so that link is partly a measurement check. Pressure is the less tautological outcome.

![Sunday DL first-second displacement vs get-off and pressure](https://cdn.jsdelivr.net/gh/mlhzer/nfl-big-data-bowl-2027@10010ec/figures/sunday_dl_first_second.png)

After forty, Sunday displacement still ranks residual get-off at ρ ≈ −0.82. After forty and EDGE/interior, residual ρ ≈ −0.84, n=69. A player bootstrap 95% interval for that residual is −0.90 to −0.70. That residual sign holds in every class: 2023 −0.82 n=27, 2024 −0.85 n=24, 2025 −0.71 n=18. Leave-one-player residual stays between −0.87 and −0.83.

The residual sign also holds after team adjustment (ρ ≈ −0.74), opponent adjustment (ρ ≈ −0.78), weight (ρ ≈ −0.82), and in the rookie season (ρ ≈ −0.81, n=59). Down, score-state, quarter, and week residuals stay between −0.89 and −0.76. The 0.8 s and 1.2 s windows track the locked 1.0 s clock at ρ ≈ 0.98 and 0.99. Displacement IQR is 0.35 yd. Median speed at snap is 0.23 yd/s, so the locked window starts near rest. The public notebook recomputes this residual, the bootstrap interval, and the Combine-clock nulls from the attached competition data.

![Sunday DL residual get-off after the official forty](https://cdn.jsdelivr.net/gh/mlhzer/nfl-big-data-bowl-2027@10010ec/figures/sunday_dl_forty_residual.png)

Named residuals are ranked inside position. EDGE median forty is 4.67 s. Interior median forty is 5.09 s.

| Player | Role | Forty (s) | Get-off (s) | Sunday 1s (yd) | Pressure | Scout use |
| --- | --- | --- | --- | --- | --- | --- |
| Isaiah McGuire | EDGE | 4.76 | 0.90 | 2.17 | 0.070 | slower forty, residual-fast get-off |
| Tyrus Wheat | EDGE | 4.65 | 1.13 | 1.69 | 0.056 | faster forty, residual-slow get-off |
| Zeek Biggers | Interior | 5.14 | 0.99 | 1.97 | 0.049 | slower forty, residual-fast get-off |
| Byron Murphy | Interior | 4.87 | 1.15 | 1.69 | 0.089 | faster forty, residual-slow get-off |

Those residuals are a get-off board. They are not a pressure ranking: Kyle Kennard is a residual-fast EDGE get-off with pressure rate 0.020, and Byron Young is a residual-slow EDGE get-off with pressure rate 0.109. After forty and position, residual pressure is ρ ≈ 0.33, n=69, and 2025 residual pressure is ρ ≈ 0.03, n=18. Team adjustment keeps the residual get-off sign in every class and moves some names: McGuire and Wheat leave the top lists, while Kennard and Javon Solomon become residual-fast EDGE names. Opponent-adjusted residuals stay closer to the raw board.

Locked Combine DL clocks do not recover that residual get-off. Versus get-off residual after forty and EDGE/interior, pass-rush time-to-5 is ρ ≈ −0.12, n=69, and body-control displacement is ρ ≈ −0.10, n=66. Hoop time-to-5 is ρ ≈ 0.27, n=62; 2023 and 2025 miss, and the hoop drill is still a late finish. Thomas Incoom remains the known hoop outlier.

![Sunday residual get-off versus locked Combine DL clocks](https://cdn.jsdelivr.net/gh/mlhzer/nfl-big-data-bowl-2027@10010ec/figures/combine_leftover_get_off.png)

## Combine clocks on the holdout board

A pooled Combine hit is not a ranking. The holdout board is the product that stops a stem sprint, a late finish, or a reconstructed forty from becoming a draft ranking. Every row keeps a pooled sign. No row keeps a year-stable ranking that also survives position, detector, and football-sense checks.

![Combine clocks and draft-class holdouts](https://cdn.jsdelivr.net/gh/mlhzer/nfl-big-data-bowl-2027@10010ec/figures/holdout_scoreboard.png)

### OL wave plant-burst

OL with at least 40 pass-block snaps, n=73: burst vs sack rate ρ ≈ −0.41. Burst vs official forty is near zero. Residual burst vs sack after forty, weight, and draft is ρ ≈ −0.36, n=59. Career tackles carry the sack link (ρ ≈ −0.41, n=30). Guards do not clear p=0.05. The 2025 class is ρ ≈ −0.29, n=22.

The season-split board shows the same players across NFL seasons. 2023 draftees keep a negative sack sign. The 2024 class fades from ρ ≈ −0.43 in 2024 to ρ ≈ −0.12 in 2025. Year-by-position signs swap: 2024 tackles are near zero, and 2025 guards are near zero. After team-season sack adjustment, ρ ≈ −0.19, p≈0.11. Complete-forty residual sack after forty is ρ ≈ −0.37, n=59, and no class clears p=0.05. The wave drill has one attempt per player, so reliability is unknown. Named sense stays mixed: Zach Frazier is high-burst and low-sack, and Tate Ratledge is low-burst and low-sack. Sunday OL first-second displacement is a distress signal, fails the 2025 sack check, and Combine wave burst does not translate to that Sunday quantity.

![OL wave burst links by draft class and NFL season](https://cdn.jsdelivr.net/gh/mlhzer/nfl-big-data-bowl-2027@10010ec/figures/ol_season_split_links.png)

Pass-pro mirror time-to-2 vs career sack is ρ ≈ −0.23, n=73. In 62% of events, speed falls back below 1 yd/s before the first 2 yd/s frame, so the clock waits for a later shuffle cycle. The sack link appears only in the 2025 NFL season. PASS_RUSH_DROP brake reliability is ρ ≈ 0.00 and is withdrawn. Fold-pull clocks do not rank pass-block outcomes.

### CB clocks

CB 45-degree time-to-5 vs coverage EPA is ρ ≈ −0.53, n=41. 2023 is ρ ≈ −0.06. 2023 attempt reliability is ρ ≈ −0.30. The later y-break is more reliable and does not rank coverage EPA (ρ ≈ 0.09). The 2024 class career link is a year-2 result for the time-to-5 clock: 2024-season EPA ρ ≈ −0.01, n=17; 2025-season EPA ρ ≈ −0.69, n=17.

![2024 CB class career link is a year-2 result](https://cdn.jsdelivr.net/gh/mlhzer/nfl-big-data-bowl-2027@10010ec/figures/cb_2024_season_split.png)

LINE time-to-5 tracks career EPA at ρ ≈ −0.46, n=40, and is the same stem-acceleration family. 2023 still misses. The 90-degree break clock keeps a negative career sign in every class, including 2023 (ρ ≈ −0.43, n=12). Complete cases, n=36: residual after forty, size, and draft ρ ≈ −0.45. Time-to-5 tracks break time at ρ ≈ 0.91. Season splits still fail: 2023 rookies reverse and 2024 rookies are near zero. Complete-forty residual EPA after forty is ρ ≈ −0.42, n=36, and no class clears p=0.05. Named sense stays mixed: Quinyon Mitchell is fast-break and negative-EPA.

### Remaining position drills

Combine EDGE hoop and pass-rush features do not currently beat forty, weight, and draft slot. Pass-rush time-to-5 is a real curved rush clock (median 1.9 s) and still fails EDGE, 2024, reliability, and the residual after forty. Remaining body-control, long-pull, short-zone, WR stem, TE, and safety clocks fail year, position, reliability, or sample-size checks.

## What a club should do

Use Sunday first-second displacement as the tracking check. Chop Robinson and Will Anderson sit at the fast end with get-off near 0.84 s. Keondre Coburn and P.J. Mustipher sit at the slow end with get-off above 1.19 s. Do not treat the pooled Sunday pressure link as a 2025 EDGE ranking.

OL forty vs sack is weaker (ρ ≈ −0.25, n=59) and 2024 reverses. CB forty vs coverage EPA is ρ ≈ 0.16, n=36. Sunday WR first-second displacement vs separation is ρ ≈ 0.43, n=59; that board tracks cushion, the play-level link is tiny, and 2024 residual separation after cushion and forty reverses. Sunday CB displacement vs coverage EPA is ρ ≈ 0.31, n=41, and 2023 is ρ ≈ 0.10.

Development cue: match the clock to the named drill task. On the OL wave, coach the plant-and-go from a near-stop, not the late finish sprint. On CB breaks, coach when the corner leaves the stem, not stem acceleration. On DL Combine drills, separate setup, first movement, and finish. A late finish, a stem sprint, or a reconstructed forty is not a first-step or break ranking.

Limits: three draft classes, one attempt on several drills, and 2025 clip lengths that differ from 2023–2024. Sunday get-off is partly the same first-movement quantity as first-second displacement. Combine tracking is currently stronger as a task audit and development cue than as a replacement ranking.

Public notebook: https://www.kaggle.com/code/mlhzer/nfl-big-data-bowl-2027-public-notebook
