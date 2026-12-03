# v1.9 Benchmark

## What changed from v1.8

Full augmentation round, no hyperparameter changes: every intent below 80 samples (20 of 21 — all except `doctor_info`, already at 97) was brought up to exactly 80, per agy's original review recommendation. 702 new samples, `data/intents.csv` 995 → 1697. Full resplit (deliberate, one-time, per the discipline established when this round was planned): 1442 train / 255 test, every class now has 12 test rows (`doctor_info` 15) — up from as few as 4-7. Trained via Colab, same hyperparameters as every prior round.

## Result

```
python3 benchmark/eval.py

Test samples : 255
Validation Accuracy : 0.9098
Validation F1 Macro : 0.9100

                    precision    recall  f1-score   support

   billing_payment       1.00      0.83      0.91        12
    blood_donation       1.00      0.92      0.96        12
  book_appointment       0.69      0.92      0.79        12
cancel_appointment       0.85      0.92      0.88        12
     check_booking       0.92      0.92      0.92        12
         complaint       1.00      0.83      0.91        12
   department_info       1.00      1.00      1.00        12
       doctor_info       0.82      0.93      0.88        15
         emergency       0.92      1.00      0.96        12
           goodbye       0.92      1.00      0.96        12
          greeting       1.00      0.92      0.96        12
         home_care       1.00      0.67      0.80        12
  human_escalation       0.86      1.00      0.92        12
    insurance_info       1.00      1.00      1.00        12
       lab_results       0.92      1.00      0.96        12
   patient_records       1.00      0.92      0.96        12
 prescription_info       0.92      0.92      0.92        12
    second_opinion       1.00      0.92      0.96        12
      visitor_info       0.77      0.83      0.80        12
         wait_time       1.00      0.67      0.80        12
     working_hours       0.80      1.00      0.89        12

          accuracy                           0.91       255
         macro avg       0.92      0.91      0.91       255
      weighted avg       0.92      0.91      0.91       255
```

**90.98%/91.00%, up from v1.8's 87.33%/85.44% — the best result in this project's history, on a test set 70% larger and far less noisy (12 rows/class vs. 4-7).** `emergency` hit a clean 1.00 recall. `blood_donation`, `insurance_info`, `department_info` all at or near perfect.

## All three previously-open issues from `CLAUDE.md`'s "Next retrain" list are resolved — checked directly, not assumed

| Phrase | Prior status | v1.9 |
|---|---|---|
| "هل مسموح بالزيارة في الإجازات" (v1.8's `home_care`→`visitor_info` leak via "زيارة" vocabulary) | misclassified `home_care`, 0.277 conf | **`visitor_info`, 0.975 conf** — fixed |
| "أبغى علاج منزلي لكبير السن" (the `home_care`↔`prescription_info` "علاج" boundary, stubborn since v1.7) | misclassified `prescription_info`, 0.852 conf (got *more* confidently wrong in v1.8) | **`home_care`, 0.978 conf** — fixed |
| "ما الأعمار المسموح لها بالتبرع" (`blood_donation` age-eligibility, weak since v1.7) | misclassified `prescription_info`, 0.275 conf even as a training row | **`blood_donation`, 0.976 conf** — fixed |

Deliberately avoiding "زيارة"-heavy phrasing in this round's `home_care` samples (per the v1.8 postmortem) appears to have worked exactly as intended, and the broader data volume seems to have resolved the other two without either being specifically targeted this round — consistent with the pattern seen in v1.6 and v1.8 where sharpening/growing the dataset broadly improves calibration on unrelated boundaries too.

## The real caveat: the model is more accurate but also more confidently wrong on what it still misses

The regression suite improved to 90.7% (117/129, up from v1.8's 89.1%), and below-gate correct answers dropped sharply (19 → 4) — the model is far better calibrated on balance. But the 12 remaining regression-suite failures are now almost all high-confidence (0.94-0.98), where v1.8's failures were mostly low-confidence and safely fell through to the Tier-3 fallback. Example: "لغيت موعدي بالغلط، كيف أحدد وحدة جديدة" was a safe below-gate miss in v1.8 (0.289 conf); in v1.9 it's misclassified as `check_booking` at 0.969 confidence — which now clears the production gate. **This is the exact overconfidence risk agy flagged when recommending label smoothing** (see `CLAUDE.md`'s Next Retrain section) — this benchmark is the concrete evidence for it, not just a theoretical concern anymore.

## New labeling ambiguities this round's own data introduced — worth a look before the next round

Tracing the test-set misses in `home_care`, `wait_time`, `visitor_info`, and `book_appointment` (the four weakest this round) turned up a mix of pre-existing ambiguities and a few this round's own phrasing created:

- **Pre-existing, not new**: "هل عندكم طبيب متخصص في السكري" is labeled `book_appointment` in the original dataset but the model calls it `doctor_info` (0.983) — arguably the *model* has the more defensible read here (it's asking whether a specialist exists, not asking to book one). Not something this round caused.
- **New, from this round's `wait_time` additions**: "فيه صالة انتظار مريحة إذا طال الوقت" (a comfortable waiting lounge) competes directly with the pre-existing `visitor_info` convention for "غرفة انتظار" (waiting room) phrasing — predicted `visitor_info` (0.922). Two similar concepts, two different intents.
- **New, from this round's `visitor_info` additions**: "هل لازم أسجل عند الأمن قبل الدخول للقسم" (do I need to register with security) reads as a booking-registration pattern — predicted `book_appointment` (0.789).
- **New, from this round's `home_care` additions**: "كيف ألغي موعد الخدمة المنزلية المجدول" (cancel the scheduled home-care service) is dominated by "كيف ألغي موعد" — predicted `cancel_appointment` (0.982), arguably reasonably.

None of these are dangerous (wrong department/booking-flow answers, not missed emergencies), but they're real, traceable boundary conflicts this round's phrasing created between `wait_time`/`visitor_info` and between `home_care`/`cancel_appointment`/`visitor_info`. Worth a contrastive-phrasing pass next round rather than more volume.

## Conclusion

Best result yet by a wide margin, on a benchmark that's finally large enough per class to trust. All three previously-open issues resolved and verified directly. The trade-off to watch: better calibration on average, but the residual failures are now higher-confidence and more likely to clear the production gate — concrete motivation for prioritizing label smoothing next round, alongside a small contrastive-phrasing cleanup for the boundary conflicts this round's own new phrasing introduced.

Old model preserved at `model_backup_v1.8/` for rollback (`model_backup_v1.7/` deleted 2026-09-20 — superseded).
