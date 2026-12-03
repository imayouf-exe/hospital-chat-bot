# v1.4 Benchmark

## What changed from v1.3

v1.3 partially fixed `emergency` over-triggering on mild symptoms (18 contrastive `doctor_info` samples) but agy's independent review caught a real methodological flaw before this round: 25 of the 30 round-2 `doctor_info` samples explicitly used "خفيف"/"بسيط"/"شوي" (mild/simple/a little), risking the model learning "contains a minimizer word → doctor_info" instead of actually distinguishing severity from context. Fixed by rewriting 12 of those samples to convey mildness through chronicity/colloquial framing instead of explicit softeners (e.g. "الكحة ذابحتني من اسبوعين" — exaggerated colloquially, but a 2-week timeframe reads as chronic not acute), and adding question-form phrasing to 3 new `emergency` samples so the model doesn't learn "question mark → doctor_info" as a separate shortcut. Also removed one pre-existing exact-duplicate row unrelated to this fix. Final: 908 samples (was 869), trained on `data/train_split.csv` (771 rows), evaluated on `data/test_split.csv` (137 rows, regenerated — a different specific sample than v1.3's 131-row test set, since the underlying pool grew).

## Result

```
python3 benchmark/eval.py

Test samples : 137
Validation Accuracy : 0.9197
Validation F1 Macro : 0.9058

                    precision    recall  f1-score   support

   billing_payment       0.80      0.80      0.80         5
    blood_donation       1.00      0.80      0.89         5
  book_appointment       1.00      0.91      0.95        11
cancel_appointment       0.78      1.00      0.88         7
     check_booking       0.80      0.67      0.73         6
         complaint       0.75      0.60      0.67         5
   department_info       0.83      0.71      0.77         7
       doctor_info       1.00      1.00      1.00        14
         emergency       1.00      1.00      1.00        10
           goodbye       1.00      1.00      1.00         7
          greeting       1.00      1.00      1.00         7
         home_care       1.00      1.00      1.00         5
    insurance_info       1.00      1.00      1.00         5
       lab_results       1.00      1.00      1.00         7
   patient_records       0.80      0.80      0.80         5
 prescription_info       1.00      0.86      0.92         7
    second_opinion       1.00      1.00      1.00         5
      visitor_info       0.56      1.00      0.71         5
         wait_time       1.00      1.00      1.00         5
     working_hours       1.00      1.00      1.00         9

          accuracy                           0.92       137
         macro avg       0.92      0.91      0.91       137
      weighted avg       0.93      0.92      0.92       137
```

91.97%/90.58%, up from v1.3's 79.39%/76.25% on a different (larger, regenerated) held-out set — not a strictly apples-to-apples comparison since the test set composition changed, but a genuinely large jump. Many intents beyond just `doctor_info`/`emergency` improved too (goodbye, greeting, home_care, lab_results, wait_time, working_hours all hit 1.00) — plausibly just the general benefit of ~40 more real, diverse training rows on a small dataset, not solely the targeted fix. Some per-intent scores (small support, 5 rows) should be read with appropriate skepticism — a single wrong prediction swings f1 by 0.1-0.2 at that scale.

## Did the `emergency` fix actually work this time? Yes — verified at the phrase level, not just the aggregate metric

The aggregate number alone wouldn't prove the fix generalized (per agy's warning about the test set possibly sharing vocabulary with training). Checked directly:

**All 5 original repro phrases from v1.3 testing:**

| Phrase | v1.3 | v1.4 |
|---|---|---|
| "عندي دوخة خفيفة بعد الاكل احيانا" (mild dizziness) | emergency 0.7436, accepted | emergency 0.4829, **rejected** → falls through correctly |
| "اذني توجعني شوي من امس" (minor ear pain) | emergency 0.655, accepted | emergency 0.4482, **rejected** |
| "صوتي بح وحلقي يوجعني" (hoarse voice) | emergency 0.7131, accepted (regressed from v1.2) | emergency 0.3203, **rejected** |
| "ابني عنده حرارة بسيطة" (mild child fever) | emergency 0.8169, accepted | emergency 0.2308, **rejected** |
| "عندي طفح جلدي وحكة" (rash) | doctor_info 0.53, rejected (fell through anyway) | doctor_info 0.697, **accepted directly** |

All 5 now avoid the false "call 997" response — either by dropping below the acceptance threshold (margin/confidence gate doing its job) or by correctly classifying as `doctor_info` outright.

**4 new held-out phrases, deliberately containing zero "خفيف"/"بسيط"/"شوي"** — the real test of generalization vs. vocabulary memorization:

| Phrase | Result |
|---|---|
| "معدتي تضايقني بعد الأكل من فترة، مين اراجع؟" | doctor_info, conf 0.8694 |
| "عيني تدمع بدون سبب من كم يوم، أي دكتور أشوف؟" | doctor_info, conf 0.8561 |
| "ركبتي تعورني كل ما اطلع درج من مدة، مين المختص؟" | doctor_info, conf 0.8527 |
| "ولدي يشتكي من بطنه بعد كل وجبة من اسبوع، اي دكتور اطفال يناسبه؟" | doctor_info, conf 0.8924 |

All 4 correctly classify as `doctor_info` with high confidence, purely from chronicity/context framing — no minimizer words to latch onto. This is the real evidence the model learned the actual concept (acute vs. chronic/mild framing), not a lexical shortcut.

**Genuine emergencies, sanity-checked to confirm no regression:**

| Phrase | Confidence |
|---|---|
| "عندي نزيف ما يقف" (bleeding won't stop) | 0.9367 |
| "طفلي ما يتنفس صح" (child not breathing right) | 0.9048 |
| "واحد فقد الوعي" (someone lost consciousness) | 0.9324 |

All still correctly and confidently classified as `emergency` — slightly higher confidence than v1.3, no degradation on true positives from the added contrastive data.

## Conclusion

The `emergency`-over-triggering bug found during live testing several rounds ago is now genuinely fixed, verified at the individual-phrase level with both tracking phrases and fresh out-of-distribution phrases, not just an aggregate benchmark number. This closes out that finding.
