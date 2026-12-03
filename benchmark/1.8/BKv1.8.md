# v1.8 Benchmark

## What changed from v1.7

Targeted contrastive-phrasing round on `home_care` and `blood_donation`, the two intents `BKv1.7.md`'s phrase-level tracing confirmed as a real, 2-round boundary-confusion pattern (not noise): `home_care` losing to `billing_payment`/`prescription_info`/`department_info`/`doctor_info`/`visitor_info` via shared keywords, `blood_donation` losing to `billing_payment` via "بنك" and to `insurance_info` on age-eligibility phrasing. Added 17 new samples: 10 `home_care` (two per attractor boundary), 7 `blood_donation` (three targeting "بنك الدم" explicitly, three targeting age-eligibility, one general condition question). `data/intents.csv` grew 978 → 995. Unlike v1.7, this necessarily reshuffles the *entire* train/test partition (verified in the prior round that `make_split.py` with a fixed seed still redistributes existing rows when the input size changes) — a deliberate, one-time full resplit for this data-growth round rather than the piecemeal approach that would break attribution. New split: 845 train / 150 test (`home_care` test rows 5→7, `blood_donation` 5→6). Trained via Colab, same hyperparameters as every prior round.

## Result

```
python3 benchmark/eval.py

Test samples : 150
Validation Accuracy : 0.8733
Validation F1 Macro : 0.8544

                    precision    recall  f1-score   support

   billing_payment       0.60      0.60      0.60         5
    blood_donation       1.00      1.00      1.00         6
  book_appointment       0.92      1.00      0.96        11
cancel_appointment       0.78      1.00      0.88         7
     check_booking       1.00      1.00      1.00         6
         complaint       0.86      0.86      0.86         7
   department_info       0.78      1.00      0.88         7
       doctor_info       0.94      1.00      0.97        15
         emergency       1.00      1.00      1.00        10
           goodbye       1.00      1.00      1.00         7
          greeting       1.00      1.00      1.00         7
         home_care       0.62      0.71      0.67         7
  human_escalation       1.00      0.80      0.89         5
    insurance_info       1.00      0.80      0.89         5
       lab_results       1.00      0.86      0.92         7
   patient_records       1.00      0.60      0.75         5
 prescription_info       0.67      0.67      0.67         6
    second_opinion       0.83      0.83      0.83         6
      visitor_info       0.75      0.50      0.60         6
         wait_time       0.71      0.83      0.77         6
     working_hours       0.88      0.78      0.82         9

          accuracy                           0.87       150
         macro avg       0.87      0.85      0.85       150
      weighted avg       0.88      0.87      0.87       150
```

**87.33%/85.44%, essentially flat versus v1.7's 87.07%/85.03% (+0.26/+0.41) — but that flatness hides real movement in both directions.** Not a repeat of v1.5's "small-dataset instability from adding rows" story on its own; there's a specific, traceable cause behind the intents that moved.

## `blood_donation`: 0.60 → **1.00** recall/precision/f1 — the cleanest result this project has had

All 6 test rows correct. The `regression_suite.csv` picture is consistent but not perfect: 6 of 8 `blood_donation` phrases now pass (up from an untracked baseline — this intent wasn't previously a suite focus), including all three "بنك الدم" phrasings. One residual weak point: "ما الأعمار المسموح لها بالتبرع" (allowed donation ages) — the exact phrase flagged as a miss in `BKv1.7.md` — happened to land in `train_split.csv` after this round's resplit, so the model was trained on it directly, yet it *still* predicts `prescription_info` at low confidence (0.275) in the regression check. Being a training row now rather than a true generalization test, this isn't as strong a signal as the other 5, but it does mean the age-eligibility phrasing itself is still not cleanly learned even with 3 new contrastive samples nearby. Worth a stronger, more direct rewrite next round rather than assuming this round's fix fully covers it.

## `home_care`: 0.40 → **0.71** recall, but precision dropped 1.00 → 0.62 — a real trade, not a clean win

Traced all 7 test rows directly:

| Phrase | Predicted | Result |
|---|---|---|
| "ما رقم قسم الرعاية المنزلية" | home_care (0.773) | **Fixed** — this exact phrase was a miss in v1.7 |
| "وش رقم قسم متابعة الحالات في المنازل" | home_care (0.694) | correct |
| "ما الخدمات التي تقدمونها في المنزل" | home_care (0.507) | correct |
| "أبغى متابعة علاج والدتي المزمن عن طريق زيارة منزلية دورية" | home_care (0.592) | correct |
| "هل عندكم ممرضة تجي المنزل" | home_care (0.749) | correct |
| "أبغى علاج منزلي لكبير السن" | **prescription_info** (0.852) | **Still wrong — and more confidently wrong than in v1.7 (was 0.614)** |
| "أبغى طبيب يراجع والدتي في البيت" | **book_appointment** (0.362) | New miss (this exact row wasn't in v1.7's test set) |

Two of the three original attractor categories this round targeted (`department_info`-via-"قسم", general home-service framing) are fixed. The `prescription_info`-via-"علاج" boundary is not — despite adding contrastive `علاج`+home_care samples, this specific phrasing got *more* confidently wrong, meaning the new samples didn't clearly separate the boundary the way they were meant to. That's the one finding here worth taking seriously into the next round rather than declaring "علاج" fixed.

**The real cost: `home_care`'s new samples leaned on "زيارة" (visit) vocabulary, and it's now bleeding into `visitor_info`.** Traced directly:

```
[visitor_info] -> home_care  conf=0.277   "هل مسموح بالزيارة في الإجازات"
```

This is the same shape of problem as v1.4's minimizer-word lexical-shortcut risk (agy's original catch): adding several "زيارة منزلية" home_care samples this round apparently strengthened "زيارة" as a home_care signal broadly, not just in the home-visit context, enough to pull a generic hospital-visiting-hours question toward it. Confidence is low (0.277, well below the production gate, so it safely falls to Tier 3 rather than misinforming anyone) — not a safety issue, but a real, traceable side effect of this round's specific word choices. The other two `visitor_info` misses ("متى أقدر أزور المريض" → `working_hours`, "وين ألقى غرفة الانتظار..." → `wait_time`) are pre-existing keyword confusions unrelated to this round's changes — both already appear in v1.7's regression-suite baseline.

## Regression suite: 81.4% → **89.1%** (105/129 → 115/129) — the number that best reflects this round

`eval.py`'s near-flat aggregate undersells this round. The regression suite — mostly novel phrasing, not drawn from `intents.csv` — shows a real broad generalization improvement, including one bonus fix unrelated to this round's target: the `emergency` phrase that was still misclassified as `book_appointment` in v1.7 ("أبي التدخل السريع" + sudden severe headache) now correctly classifies as `emergency` (0.541 confidence — still below the production gate, but no longer wrong). This mirrors v1.6's unplanned `human_escalation` generalization bump — sharpening one boundary sometimes improves calibration broadly. Full pass/fail list in `benchmark/1.8/regression_check_output.txt`.

**One methodology note for future rounds:** a few of the suite's pinned historical phrases (e.g. the age-eligibility one above) originate from `intents.csv` itself, so a resplit can move them into `train_split.csv`, quietly turning a generalization check into a memorization check for that phrase. Worth keeping in mind when reading future diffs — a newly-passing pinned phrase isn't fully trustworthy as a generalization signal if it just moved into the training set.

## Conclusion

Real progress on both intended targets — `blood_donation` is effectively solved, `home_care` recall nearly doubled — at the cost of one traceable, low-severity side effect (`visitor_info` losing some precision to `home_care`'s expanded "زيارة" vocabulary) and one attractor boundary (`home_care`/`prescription_info` via "علاج") that didn't respond to this round's fix. The regression suite's +7.7-point jump is the more meaningful number here than `eval.py`'s near-flat aggregate. Next round should prioritize: a `home_care` vs. `visitor_info` contrastive pass now that the leakage is understood, a stronger rewrite of the "علاج"-adjacent `home_care` phrasing, and the age-eligibility `blood_donation` phrasing.

Old model preserved at `model_backup_v1.7/` for rollback (`model_backup_v1.6/` deleted 2026-09-20 — superseded).
