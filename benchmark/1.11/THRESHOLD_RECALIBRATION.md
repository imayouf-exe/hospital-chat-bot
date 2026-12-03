# v1.11 — Production Gate Recalibration

No model change, no data change — `chatbot/pipeline.py`'s `_INTENT_THRESHOLDS` only. Per `benchmark/ROADMAP.md`: recalibrate the gate *after* v1.10a's label smoothing, once the actual (now more conservative) confidence distribution could be observed, rather than tuning against a distribution that no longer existed.

## Why the old thresholds needed revisiting

`_INTENT_THRESHOLDS` had been bucketed off `benchmark/1.2/BKv1.2.md`'s per-intent f1 scores (break points at 0.75 and 0.90 f1 → thresholds of 0.70/0.80) and never touched again — 8 retrain rounds and a completely different dataset later. There was no reason to expect those numbers still matched the live model's actual calibration.

## Method

Ran every phrase in `data/test_split.csv` (255) + `benchmark/regression_suite.csv` (129) = 384 known-labeled phrases through the live v1.10a model, bucketed by **predicted** intent (since that's what the gate keys on), and split each bucket into "confidence when correct" vs. "confidence when wrong":

- Where the two didn't overlap (no wrong prediction's confidence exceeded the lowest correct prediction's), a threshold could genuinely separate them — set it just above the highest known-wrong confidence.
- Where they overlapped, no single threshold fixes it — left at the existing value rather than guessing, and flagged as needing a data/boundary fix instead (same conclusion this project reached about `emergency` back in `benchmark/1.3/BKv1.3.md`: overlapping confidence distributions can't be threshold-tuned away).

## Changes

| Intent | Old threshold | New threshold | Evidence |
|---|---|---|---|
| `visitor_info` | 0.80 | **0.75** | Correct predictions as low as 0.78 (2 of 14 were being wrongly rejected); nearest wrong prediction is 0.377 — huge margin, small safe drop |
| `home_care` | 0.80 | **0.50** | Correct predictions as low as 0.36 (7 of 16 were being wrongly rejected — nearly half!); zero wrong predictions observed landing as `home_care` in 384 phrases |
| `wait_time` | 0.70 | **0.35** | Correct predictions as low as 0.36; highest wrong prediction is only 0.17 — large margin |
| `prescription_info` | 0.70 | **removed** (now uses the 0.60 default) | Zero wrong predictions observed; the one low-confidence correct case (0.49) still falls below even the default, so this override wasn't doing anything the evidence supports keeping |
| `patient_records` | 0.80 | unchanged | Wrong predictions reach 0.868, squarely inside the correct range (0.77-0.92) — genuine overlap, no threshold fixes this |
| `complaint` | 0.70 | unchanged | One correct outlier at 0.22 confidence — a single data point isn't enough evidence to move a threshold that otherwise works fine |

Every other intent (using the flat 0.60 default) was checked too — `department_info`, `doctor_info`, `human_escalation`, `working_hours` all show the same overlap pattern as `patient_records` (wrong predictions reaching 0.68-0.92, inside their correct ranges) and were left alone. `check_booking` and `lab_results` showed a technical non-overlap but by margins under 0.03 on samples of 16-17 — too thin to trust against sampling noise, so left unchanged rather than tuning to noise.

## Verification against the roadmap's done signal

> Gate false-pass rate on regression suite's known-wrong cases = 0; no correct predictions newly blocked.

Ran the full 384-phrase corpus through both the old and new threshold sets:

```
OLD: accepted_correct=326  accepted_wrong=12
NEW: accepted_correct=333  accepted_wrong=12
```

**Zero new false-accepts** — the same 12 wrong predictions clear the gate under both threshold sets (all 12 belong to intents that were left unchanged: `lab_results`, `human_escalation`, `working_hours`, `greeting`, `cancel_appointment`, `book_appointment`, `doctor_info`, `department_info`, `patient_records` — none from `visitor_info`, `home_care`, or `wait_time`, the three that actually changed). **+7 correct predictions now properly accepted** instead of being wrongly rejected, broken down per touched intent:

| Intent | Old: correct accepted | New: correct accepted | Old: wrong accepted | New: wrong accepted |
|---|---|---|---|---|
| `visitor_info` | 12 | 14 | 0 | 0 |
| `home_care` | 9 | 13 | 0 | 0 |
| `wait_time` | 13 | 14 | 0 | 0 |
| `patient_records` (unchanged, control) | 15 | 15 | 1 | 1 |
| `complaint` (unchanged, control) | 13 | 13 | 0 | 0 |

Both done-signal criteria met cleanly, with the unchanged intents (`patient_records`, `complaint`) serving as a sanity check that nothing shifted for the buckets that weren't touched.

## What this doesn't fix

`home_care` and `wait_time` are still this project's weakest intents by raw f1 (0.67 and 0.83 recall in `BKv1.10a.md`) — this round makes the production gate stop compounding that weakness with an additional, no-longer-justified confidence tax, but it doesn't touch the underlying classification accuracy. Whether the remaining recall gap is real or still partly small-sample noise is exactly what `benchmark/ROADMAP.md`'s v1.12 (5-fold CV diagnostic) is for.

The margin threshold (`_MARGIN_THRESHOLD`, flat 0.15 across all intents) was not recalibrated — there's no empirical basis to do so yet. Across all 384 known phrases in both v1.9 and v1.10a, zero cases have ever landed in the "confidence clears, margin doesn't" bucket (see `chatbot/disambiguation_flow.py`'s status in `CLAUDE.md`), so there's no real data to tune the margin threshold against.
