# v1.10a Benchmark

## What changed from v1.9

Pure training-mechanics change, zero data changes: added `label_smoothing_factor=0.1` to `TrainingArguments` in `notebooks/train_classifier.ipynb`, nothing else. Same 1697-sample dataset, same 1442/255 split, same everything else (`lr=2e-5`, `batch_size=8`, `epochs=10`, `warmup_steps=50`, `weight_decay=0.01`, `patience=3`).

This is **v1.10a specifically, not the originally-planned bundled v1.10** (layer freeze + label smoothing together). Deviated from that plan per an independent reviewer's (agy's) own pushback when asked to help draft a longer-term roadmap: bundling the two risked not being able to tell which one caused a given result, breaking this project's single-variable discipline for no real reason since label smoothing alone directly targets the specific problem v1.9 surfaced. Layer freezing (v1.10b) is now a candidate for its own round only if a distinct overfitting signal remains — see `benchmark/ROADMAP.md`.

## Result

```
python3 benchmark/eval.py

Test samples : 255
Validation Accuracy : 0.9137
Validation F1 Macro : 0.9132

                    precision    recall  f1-score   support

   billing_payment       0.91      0.83      0.87        12
    blood_donation       1.00      0.92      0.96        12
  book_appointment       0.85      0.92      0.88        12
cancel_appointment       0.92      0.92      0.92        12
     check_booking       0.86      1.00      0.92        12
         complaint       1.00      0.75      0.86        12
   department_info       1.00      0.92      0.96        12
       doctor_info       0.82      0.93      0.88        15
         emergency       1.00      1.00      1.00        12
           goodbye       1.00      0.83      0.91        12
          greeting       0.86      1.00      0.92        12
         home_care       1.00      0.67      0.80        12
  human_escalation       0.86      1.00      0.92        12
    insurance_info       1.00      1.00      1.00        12
       lab_results       0.86      1.00      0.92        12
   patient_records       0.92      0.92      0.92        12
 prescription_info       1.00      0.92      0.96        12
    second_opinion       1.00      1.00      1.00        12
      visitor_info       0.91      0.83      0.87        12
         wait_time       0.83      0.83      0.83        12
     working_hours       0.80      1.00      0.89        12

          accuracy                           0.91       255
         macro avg       0.92      0.91      0.91       255
      weighted avg       0.92      0.91      0.91       255
```

**91.37%/91.32%, a modest improvement over v1.9's 90.98%/91.00%.** Small enough that this alone wouldn't be the headline — the real story is calibration, below.

## The actual point of this round: did label smoothing fix the overconfidence problem? Yes, verified directly, not assumed

`BKv1.9.md` flagged a specific, concrete risk: v1.9 was better calibrated *on average* but its residual regression-suite failures had become **more confident**, meaning wrong answers were more likely to clear the production gate. The clearest example was "لغيت موعدي بالغلط، كيف أحدد وحدة جديدة" — safely wrong at 0.289 confidence in v1.8, dangerously wrong at 0.969 in v1.9.

Checked directly against v1.10a: **that exact phrase is now wrong at 0.297 confidence — back to safely falling through to Tier 3.**

More broadly, comparing every regression-suite failure's confidence, v1.9 vs. v1.10a:

| | v1.9 | v1.10a |
|---|---|---|
| Total regression-suite failures | 12 | 12 |
| Failures at ≥0.80 confidence (would clear most intents' gate) | **9** | **2** |
| Failures below the gate (safely fall to Tier 3) | 3 | 10 |

Confidently-wrong failures dropped from 9 of 12 to 2 of 12 — a direct, measured validation of what label smoothing was added to fix. The trade-off is the flip side of the same effect: correct-but-below-gate answers rose from 4 to 8 (117/129 pass rate unchanged at 90.7%, but more of those correct answers are now conservatively routed to Tier 3 instead of being confidently accepted). That's the right trade for a healthcare chatbot — a slightly more cautious model that defers to Gemini more often beats a falsely confident one.

Two residual confidently-wrong cases remain and are worth a look next round:
- "وين أستلم تقرير التحليل الورقي" (`lab_results`→`patient_records`, 0.868, down from 0.979 in v1.9 — softer, but still clears the gate)
- "وين غرفة انتظار ذوي المرضى" (`visitor_info`→`department_info`, 0.892, down from 0.946)

Both are pre-existing confusions (not new to this round), and both got measurably less confident even though they didn't flip to correct or drop below-gate — consistent with a genuine, broad calibration shift rather than two isolated coincidences.

## The disambiguation layer (built pre-v1.10a) is still dormant — a genuinely interesting negative result

The new margin-only clarifying-question layer (`chatbot/disambiguation_flow.py`, triggers when confidence clears the bar but the top-1/top-2 margin doesn't) was built specifically anticipating that a less overconfident model would start producing more "confidently torn between two" cases. Checked directly against all 384 known phrases (regression suite + full test split): **zero margin-only-rejection cases, same as v1.9.** Label smoothing did make the model meaningfully more conservative overall — accepted count dropped from 365/384 to 338/384 — but it did that by uniformly softening confidence across the board, not by converting single sharp peaks into close two-way ties. The layer remains correctly built, tested, and ready, but hasn't found real cases to fire on yet. Worth revisiting after v1.10b (layer freezing) or a future data round, rather than assuming it needs rework.

## Conclusion

Label smoothing did exactly the specific job it was added for — cut confidently-wrong regression-suite failures from 9/12 to 2/12 — while keeping the aggregate benchmark essentially flat-to-slightly-better (91.37%/91.32% vs 90.98%/91.00%). Isolating it from layer freezing (deviating from the originally-bundled v1.10 plan) turned out to matter less for attribution risk and more for just getting a clean, specific, verifiable win. `home_care` and `wait_time` remain the weakest intents (0.67 and 0.83 recall) — same open item as before, now a candidate for the 5-fold CV diagnostic (`benchmark/ROADMAP.md`'s v1.12) to determine if that's real or still just 12-row noise.

Old model preserved at `model_backup_v1.9/` for rollback (`model_backup_v1.8/` deleted 2026-09-20 — superseded).
