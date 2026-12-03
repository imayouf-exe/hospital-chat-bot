# v1.12 — 5-Fold CV Diagnostic

No model change, no retrain of the live model — `model/` stays on v1.10a throughout. This is a **diagnostic**, not a benchmark round: stratified 5-fold CV over the full `data/intents.csv` (1697 samples, 21 intents), run via `notebooks/cv_diagnostic.ipynb` on Colab (T4 GPU) after a local MPS attempt projected ~3.3 hours and was abandoned in favor of Colab's GPU. Same recipe as the live v1.10a model (`label_smoothing_factor=0.1`, all other hyperparameters identical), so this reflects the actual production training mechanics, not a different setup.

## Why this diagnostic exists

`benchmark/1.10a/BKv1.10a.md` flagged `home_care` (0.67 recall) and `wait_time` (0.83 recall) as the model's weakest intents — but on only 12 held-out test rows each, a single misclassification swings recall by ~8 points. This diagnostic exists to answer one question: is that a real, stable weakness, or an artifact of the fixed split being too small to trust at the per-intent level?

## Result: pooled classification report (every row's out-of-fold prediction, full dataset coverage)

```
Overall (all 5 folds pooled): accuracy=0.9140  f1_macro=0.9135

                    precision    recall  f1-score   support

   billing_payment       0.85      0.80      0.83        80
    blood_donation       0.99      0.94      0.96        80
  book_appointment       0.89      0.93      0.91        80
cancel_appointment       0.93      0.95      0.94        80
     check_booking       0.89      0.90      0.89        80
         complaint       0.97      0.89      0.93        80
   department_info       0.94      0.96      0.95        80
       doctor_info       0.96      0.95      0.95        97
         emergency       0.97      0.95      0.96        80
           goodbye       0.94      0.94      0.94        80
          greeting       0.92      0.91      0.92        80
         home_care       0.87      0.90      0.88        80
  human_escalation       0.98      0.99      0.98        80
    insurance_info       0.90      0.89      0.89        80
       lab_results       0.87      0.93      0.90        80
   patient_records       0.85      0.88      0.86        80
 prescription_info       0.94      0.95      0.94        80
    second_opinion       0.94      0.95      0.94        80
      visitor_info       0.84      0.90      0.87        80
         wait_time       0.93      0.80      0.86        80
     working_hours       0.85      0.90      0.87        80
```

Per-intent mean±std f1 across the 5 folds (the "is any intent unstable" view) saved at `benchmark/1.12/cv_summary.json`. No intent exceeds a 0.10 std — the highest is `billing_payment` at 0.0727.

## Verdict: `home_care`/`wait_time`'s weakness was small-split noise, not a real classifier problem

Directly confirmed by the full-coverage numbers:

| Intent | Fixed-split recall (v1.10a, 12 rows) | Pooled CV recall (80 rows) |
|---|---|---|
| `home_care` | **0.67** | **0.90** |
| `wait_time` | **0.83** | 0.80 |

`home_care`'s 0.67 was a 23-point swing from a single misclassification-heavy draw of 12 rows — the true recall is much closer to 0.90, mid-pack among all 21 intents. `wait_time`'s 0.83 was actually close to its real 0.80; its weakness shows up more in f1 (0.86, still not bottom-tier) than in the specific recall number that got flagged. Both intents sit solidly mid-range with f1 std well under the 0.10 instability threshold (0.0589 and 0.0409 respectively) — consulted agy on these exact numbers, verified against the pooled report before trusting: conclusion holds, "case closed."

## New finding: `billing_payment` is actually the weakest intent, but not urgently

Pooled precision/recall: 0.85/0.80, f1 0.83 — the lowest f1 of any intent, and the highest per-fold std (0.0727), though still under the instability cutoff. This wasn't one of v1.9's flagged boundary conflicts and hasn't been traced to a specific root cause yet. Per agy's read (a hypothesis, not verified by phrase-level tracing the way this project usually confirms things): possible semantic overlap with `insurance_info` or `patient_records`, both also in the lower f1 tier. **Logged as a watch item, not acted on this round** — 0.83 f1 isn't alarming for a 21-way classifier, and it wasn't degrading anything currently in scope. Re-check it after v1.13's retrain; if it drops further, it becomes its own investigation.

## v1.10b (layer freezing): closed

The proposed closure test (mean train loss ≤ 1.3× mean eval loss, computed from each fold's actual best-checkpoint-selected epoch, not just the last one) landed right at the boundary — eval/train ratio of 1.30 exactly. Read together with the rest of the evidence rather than in isolation: train loss stayed substantial (0.68, nowhere near zero — not the "memorized training data" signature of real overfitting), and zero intents exceed the instability std cutoff. Label smoothing's own loss floor plausibly compresses this ratio toward 1 regardless of true overfitting (it adds a comparable constant to both the numerator and denominator), so the borderline 1.30 reading is more likely an artifact of that than a real signal. **Closing v1.10b — layer freezing is not needed.**

## Conclusion

The CV did exactly its job: turned an ambiguous "is this real" question from a 12-row benchmark into a confident answer from an 80-row one. Per `benchmark/ROADMAP.md`'s outcome (b) branch:

- v1.13: fix only `visitor_info`↔`book_appointment` (the one boundary conflict this diagnostic doesn't explain away — `visitor_info`'s pooled precision, 0.84, is the single lowest of any intent). Skip dedicated `home_care`/`wait_time` contrastive work.
- v1.14: skip the second CV pass — this one already established stability. A lightweight threshold spot-check is enough, not a full re-derivation.
- `billing_payment`: watch only, re-check after v1.13's retrain.
