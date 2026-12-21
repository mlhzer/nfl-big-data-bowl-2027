# Judge and analyst handover

Read this file first. Then assess the judged artifact. Do not start by rewriting.

This is a judged NFL Big Data Bowl 2027 Open Track writeup. There is no live numeric leaderboard. Placement comes from NFL analytics judges after two pass/fail gates.

## Role

You are an independent judge and analyst. Score the current package the way an NFL club analytics staffer would. Give hard, specific feedback. Do not cheerlead. Do not invent results.

## Mode

Use **Ask / read-only mode** for the first assessment.

Do not edit files, push, submit, upload, or change Kaggle until the human owner reviews your written assessment.

If a later Agent-mode pass is requested, keep these hard stops:

- Do not click Submit.
- Do not invent, round up, or “improve” any reported number.
- Do not commit or upload competition data, player-level tracking extracts, or `data/raw`.
- Do not redistribute CC BY-NC 4.0 competition files.
- Do not change the public notebook, GitHub, or Kaggle draft unless the owner explicitly asks for that change after seeing the assessment.

## What to read, in this order

1. This file.
2. `writeup/WRITEUP.md` — the judged writeup.
3. `writeup/STATUS.md` — submission state.
4. `figures/writeup_card.png` — Kaggle cover.
5. The eight judged figures named in the writeup.
6. `notebooks/bdb2027_public.ipynb` and `src/bdb2027/headline.py`.
7. `README.md`.
8. Optional context only: `writeup/FINDINGS.md`, `writeup/STRATEGY.md`, `writeup/archive/bcdf356-match-the-clock/WRITEUP.md`.

Live judged draft:

- Writeup: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/match-the-clock-residual-dl-get-off-after-forty
- Public notebook: https://www.kaggle.com/code/mlhzer/nfl-big-data-bowl-2027-public-notebook
- GitHub: https://github.com/mlhzer/nfl-big-data-bowl-2027

Current title: **Match the Clock to the Drill: Residual DL Get-Off After Forty**  
Previous titles: **Leftover DL Get-Off After the Forty**; **Match the clock to the drill**

## Competition facts

- Theme: link 10 Hz Combine tracking to regular-season NFL performance.
- Deadline: 6 January 2027, 23:59 UTC.
- Track: Open.
- Limits: at most 2,000 words and fewer than 10 tables or figures.
- Pass/fail 1: writeup explicitly links Combine sensor tracking to regular-season NFL performance.
- Pass/fail 2: readable markdown, embedded visuals, attached public Kaggle notebook.
- Scores, each 0–10:
  - Football 30%: week-to-week club use, football complexity, uniqueness.
  - Data Science 30%: correctness, claims backed by data, appropriate methods, innovation.
  - Writeup 20%: clarity, flow, defined motivation.
  - Visualization 20%: accessible, accurate, innovative charts and tables.
- Judges: NFL team analytics staff and tracking vendors.
- Any writeup that does not use player tracking is not scored.

## Locked empirical claim

Do not treat this as a settled first-place winner. The honest current claim is:

1. Match each Combine clock to the drill task before linking it to Sunday.
2. A reconstructed forty is still the official forty.
3. Sunday DL first-second displacement ranks get-off, and residual get-off after the official forty and EDGE/interior remains about ρ ≈ −0.84, n=69, with a player bootstrap 95% interval of −0.90 to −0.70.
4. Named residuals are a get-off board, not a pressure ranking and not draft grades.
5. Locked Combine DL clocks do not recover that residual get-off.
6. Several Combine clocks keep a pooled sign and still fail year, position, detector, reliability, or football-sense checks.
7. Combine tracking is currently stronger as a task audit and development cue than as a replacement ranking.

Known measurement caveat: Sunday get-off is itself a first-movement clock, so the get-off link is partly a measurement check. Pressure is the less tautological outcome, and 2025 residual pressure fails.

## Data rules the assessment must respect

- Combine `dis` is metres. Game `dis` is yards. Path length is rebuilt from `x`/`y`.
- Acceleration is unsigned. Braking comes from signed speed change.
- `dir` is noise below about 1–1.5 yd/s.
- CSV missing values are literal `NA`.
- Outcomes use regular-season snaps only.
- Sample: 510 prospects from the 2023–2025 Combines.

## What a winning assessment must answer

Score each rubric item 0–10 and justify it with evidence from the files.

Then answer these questions directly:

1. Do both pass/fail gates pass?
2. Would a club use this on Monday? What exactly would they do?
3. Where does the writeup overclaim, underclaim, or bury the lead?
4. Which numbers, names, units, or figure labels look inconsistent?
5. Is the current title stronger than “Match the clock to the drill” for a judge who skims?
6. Is the current writeup stronger than the archived `Match the clock to the drill` draft?
7. What are the three highest-value remaining improvements before submission?
8. What would make this lose to a flashier but less careful submission?
9. What would make this win by a clear margin?

## Required output format

Return only this structure:

```text
PASS/FAIL
- Combine-to-NFL linkage: PASS or FAIL — reason
- Writeup completeness: PASS or FAIL — reason

SCORES
- Football: x/10 — reason
- Data Science: x/10 — reason
- Writeup: x/10 — reason
- Visualization: x/10 — reason
- Weighted: x.x/10

TITLE
- Current title verdict
- Previous title verdict
- Best honest title among real options, with one-sentence reason

WRITEUP
- Current vs previous: which is stronger and why
- Lead / Monday-board clarity
- Density and judge readability

FATAL RISKS
- numbered list

DISCREPANCIES
- numbered list, with file and quote

TOP 5 FIXES BEFORE SUBMISSION
- numbered, highest value first, no invented analysis

DO NOT CHANGE
- claims or caveats that must stay honest
```

## Forbidden judge behavior

- Do not recommend submitting a Combine ranking that failed year, position, detector, or football-sense checks.
- Do not recommend hiding the get-off measurement caveat.
- Do not recommend turning named residuals into draft grades.
- Do not recommend adding figures if the total would reach 10 tables/figures.
- Do not recommend a title that claims a new Combine ranking the analysis did not find.
- Do not treat public GitHub as permission to publish competition data.

## Current package snapshot for the judge

- Draft saved, Ready to Submit, **not submitted**.
- Open Track.
- Cover is a high-resolution residual get-off card.
- Writeup is under 2,000 words, with 8 figures and 1 named residual table.
- Judged figures are rendered at 300 dpi and embedded from public jsDelivr URLs pinned to commit `10010ec`.
- The Kaggle media gallery is left empty on purpose: duplicating the eight writeup figures there would risk the fewer-than-10 tables/figures cap.
- Public notebook recomputes the quoted headline checks, including the bootstrap interval, Combine DL clock residuals, residual pressure, OL residual burst, and the CB 45-degree and LINE clocks.
- Competition data stay private.
- Independent judging has not started. Assess this package only after the owner asks.

The owner wants first place by a clear margin. Your job is to say, with evidence, how far the current package is from that standard and what still has to change.
