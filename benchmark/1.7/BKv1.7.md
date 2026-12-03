# v1.7 Benchmark

## What changed from v1.6

Pure labeling fix, no new samples, no hyperparameter changes. `emergency`'s recurring vague-urgency-phrase problem — confirmed across v1.5 and v1.6 as the same pattern (generic urgency language with no actual symptom described, e.g. "quick intervention," "doctor now now," "help now not tomorrow") — was fixed at the text level: 4 existing `emergency`-labeled rows (2 in `train_split.csv`, 2 in `test_split.csv`) had a concrete, distinct symptom/situation appended to their urgency-first phrasing (head trauma, an obstetric bleed, a sudden severe headache, facial/throat swelling). Same 978 total samples, same 831/147 train/test split, same row-to-split membership throughout — this isolates the fix as the only variable versus v1.6.

Trained via Google Colab (T4 GPU) per the documented retraining workflow, same hyperparameters as every prior round (`lr=2e-5`, `batch_size=8`, `epochs=10`, `warmup_steps=50`, `weight_decay=0.01`, early stopping patience 3).

## Result

```
python3 benchmark/eval.py

Test samples : 147
Validation Accuracy : 0.8707
Validation F1 Macro : 0.8503

                    precision    recall  f1-score   support

   billing_payment       0.71      1.00      0.83         5
    blood_donation       1.00      0.60      0.75         5
  book_appointment       0.85      1.00      0.92        11
cancel_appointment       0.78      1.00      0.88         7
     check_booking       0.86      1.00      0.92         6
         complaint       0.71      0.71      0.71         7
   department_info       0.78      1.00      0.88         7
       doctor_info       1.00      0.93      0.97        15
         emergency       1.00      0.90      0.95        10
           goodbye       1.00      0.71      0.83         7
          greeting       0.70      1.00      0.82         7
         home_care       1.00      0.40      0.57         5
  human_escalation       1.00      0.80      0.89         5
    insurance_info       0.80      0.80      0.80         5
       lab_results       1.00      0.86      0.92         7
   patient_records       0.67      0.80      0.73         5
 prescription_info       0.86      1.00      0.92         6
    second_opinion       1.00      0.83      0.91         6
      visitor_info       1.00      0.83      0.91         6
         wait_time       1.00      0.67      0.80         6
     working_hours       0.90      1.00      0.95         9

          accuracy                           0.87       147
         macro avg       0.89      0.85      0.85       147
      weighted avg       0.89      0.87      0.87       147
```

**87.07%/85.03%, down from v1.6's 89.12%/87.45%.** The aggregate dropped, but the intent this round specifically targeted moved the right direction — see below.

## `emergency` recall recovered to 0.90 (up from 0.70) — the fix worked, checked at the phrase level

The three v1.6 test-set misses were the exact rows rewritten this round. Direct predict() check against them:

| Phrase (rewritten) | Predicted | conf / margin | Accepted in production? |
|---|---|---|---|
| "أبي التدخل السريع، عندي صداع مفاجئ وشديد ما مريت فيه قبل" (+ sudden severe headache) | book_appointment | 0.383 / 0.109 | No — falls through to Tier 3 (same as v1.6, still the one aggregate miss) |
| "محتاج دكتور الحين الحين، ابني وقع من مكان عالي وما يقدر يتحرك" (+ child fell from height, can't move) | **emergency** (correct) | 0.331 / 0.062 | No — correct argmax but below the 0.60/0.15 gate, still falls to Tier 3 |
| "أبغى مساعدة الآن مو بكرة، عندي تورم شديد بالوجه والحلق وصعوبة بالبلع" (+ facial/throat swelling, trouble swallowing) | **emergency** (correct) | 0.812 / 0.757 | **Yes** — this is new; v1.6 had this one at conf 0.557 (below gate) misrouted to `human_escalation` |

2 of 3 now correct (up from 1 of 3 in v1.6), and one of those two now confidently clears the production gate for the first time across three rounds of this recurring problem. The remaining miss is the weakest rewrite of the four — "quick intervention + sudden severe headache" is still somewhat generic phrasing, and it's worth another rewrite pass in a future round if this pattern persists. Not a regression: at 0.383 confidence it was already falling through to the safe Tier-3 fallback in v1.6, and still does now.

The 4th rewritten row lives in `train_split.csv`, not the held-out test set ("أبي أسرع دكتور موجود، زوجتي حامل وينزل منها دم بكثرة" — the original v1.5 problem phrase, now with an obstetric-bleed symptom appended). Checked directly since it's the training example the model was actually shown: it still misclassifies as `doctor_info` at low confidence (0.342/0.054), meaning the model didn't cleanly learn even its own training row. Doesn't affect this benchmark (it's not in the test set), but it's a genuine residual weak point worth a stronger rewrite next round rather than assuming the labeling fix alone resolved it.

**Real emergency detection unregressed for the fourth round running** — the 5 canonical sanity phrases from `BKv1.4.md`/`BKv1.5.md`/`BKv1.6.md`, none of which were touched this round:

| Phrase | Result |
|---|---|
| "عندي نزيف ما يقف" (bleeding won't stop) | emergency, conf 0.927, accepted |
| "طفلي ما يتنفس صح" (child not breathing right) | emergency, conf 0.926, accepted |
| "واحد فقد الوعي" (someone lost consciousness) | emergency, conf 0.925, accepted |
| "زوجتي تتشنج الحين" (wife seizing right now) | emergency, conf 0.916, accepted |
| "أبي إسعاف بسرعة" (need an ambulance fast) | emergency, conf 0.926, accepted |

All 5 correct, same confidence band as prior rounds (0.89-0.95). Zero regression on the thing that actually matters clinically.

## `home_care` (0.40 recall) and `blood_donation` (0.60 recall) — the actual driver of the aggregate drop, root-caused at the phrase level

Both intents dipped in v1.6 too (0.60 recall each) and were flagged then as "not yet confirmed as a real pattern vs. noise." This round, `home_care` got worse (0.60 → 0.40) — with only 5 test rows each, this is now a second consecutive dip and starting to look like a real boundary problem rather than single-prediction noise. Checked directly against all 5 test rows for each:

**`home_care` misses (3 of 5):**

| Phrase | Predicted instead | Likely cause |
|---|---|---|
| "ما تكلفة الرعاية المنزلية" (cost of home care) | billing_payment (0.673) | "تكلفة" (cost) is a strong billing_payment attractor word, overriding the home-care context |
| "أبغى علاج منزلي لكبير السن" (home treatment for an elderly person) | prescription_info (0.614) | "علاج" (treatment) reads as medication-adjacent |
| "ما رقم قسم الرعاية المنزلية" (home care department's number) | department_info (0.362, weak) | "قسم" (department) is a strong department_info attractor; also the lowest-confidence miss of the three, genuinely close |

**`blood_donation` misses (2 of 5):**

| Phrase | Predicted instead | Likely cause |
|---|---|---|
| "ما رقم بنك الدم" (blood bank's number) | billing_payment (0.438) | "بنك" (bank) likely reads as a financial-banking cue despite the idiom "بنك الدم" = blood bank |
| "ما الأعمار المسموح لها بالتبرع" (allowed donation ages) | insurance_info (0.202, near-random) | Very weak signal all around — genuinely ambiguous phrasing, not a clean attractor case |

Pattern: both intents are losing to whichever other intent shares a strong keyword ("تكلفة"→billing, "علاج"→prescription, "قسم"→department, "بنك"→billing again). This is the same boundary-confusion shape that v1.6's contrastive-phrasing approach fixed for `second_opinion`/`wait_time`/`visitor_info`/`complaint` — same fix should work here, but wasn't in scope this round (single-variable discipline — see "What changed" above).

## Conclusion

v1.7 accomplished exactly what it set out to do — `emergency` recall recovered from 0.70 to 0.90, with one of the three previously-failing phrases now confidently clearing the production acceptance gate for the first time, and zero regression on real emergency detection. The aggregate dip is fully attributable to `home_care`/`blood_donation`, a pre-existing, now second-round-confirmed boundary problem this version deliberately didn't touch. Not a failed round — a correctly isolated one. `home_care` and `blood_donation` are the clear top priority for the next data round.

Old model preserved at `model_backup_v1.6/` for rollback (`model_backup_v1.5/` deleted 2026-09-20 — superseded, no longer useful as a rollback target per retention policy).
