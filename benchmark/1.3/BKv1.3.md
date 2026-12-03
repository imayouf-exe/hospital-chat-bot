# v1.3 Benchmark

## What changed from v1.2

Trained on 869 samples (851 + 18 new `doctor_info` contrastive samples added to address `emergency` over-triggering on mild symptoms — see `CLAUDE.md`'s Retraining section for the full samples). Same 20 intents, no new intent added.

## First uncontaminated benchmark

v1.0/v1.1/v1.2 were all trained on their entire dataset with no held-out split, so their reported numbers came from data the model had already seen. This is the first retrain since `data/make_split.py` (`random_state=42`, 85/15 stratified) existed — trained only on `data/train_split.csv` (738 rows), evaluated only on `data/test_split.csv` (131 rows, never seen during training).

```
python3 benchmark/eval.py

Test samples : 131
Validation Accuracy : 0.7939
Validation F1 Macro : 0.7625

                    precision    recall  f1-score   support

   billing_payment       0.67      0.80      0.73         5
    blood_donation       1.00      0.80      0.89         5
  book_appointment       0.83      0.91      0.87        11
cancel_appointment       0.70      1.00      0.82         7
     check_booking       0.62      0.83      0.71         6
         complaint       0.75      0.60      0.67         5
   department_info       0.86      0.86      0.86         7
       doctor_info       0.82      0.90      0.86        10
         emergency       1.00      1.00      1.00         9
           goodbye       0.83      0.71      0.77         7
          greeting       0.75      0.86      0.80         7
         home_care       1.00      0.40      0.57         5
    insurance_info       1.00      1.00      1.00         5
       lab_results       0.78      1.00      0.88         7
   patient_records       1.00      0.60      0.75         5
 prescription_info       1.00      0.83      0.91         6
    second_opinion       1.00      0.80      0.89         5
      visitor_info       0.25      0.20      0.22         5
         wait_time       1.00      0.20      0.33         5
     working_hours       0.62      0.89      0.73         9

          accuracy                           0.79       131
         macro avg       0.82      0.76      0.76       131
      weighted avg       0.82      0.79      0.78       131
```

**87.13%/86.38% (v1.2) vs 79.39%/76.25% (v1.3) is not a regression** — it's the first honest number. v1.2's score was measured on rows the model had already trained on; v1.3's is measured on genuinely unseen data. This is what real generalization performance looks like, not what a partially-memorized-training-set score looks like.

Weakest this round: `visitor_info` (f1 0.22, 5 support), `wait_time` (f1 0.33, 5 support), `home_care` (f1 0.57, 5 support) — small held-out support (5 rows each) makes these numbers noisy in either direction; worth more training samples for these intents specifically before reading too much into the exact figures.

## Did the `emergency` contrastive samples work? Mixed.

Tested the same 5 repro phrases from live testing (not part of `test_split.csv`, deliberately out-of-distribution phrasing):

| Phrase | v1.2 confidence | v1.3 confidence | Fixed? |
|---|---|---|---|
| "عندي طفح جلدي وحكة... مين اشوف" (rash) | 0.63 (accepted as emergency) | 0.53, → `doctor_info`, rejected | **Yes** |
| "عندي دوخة خفيفة بعد الاكل" (mild dizziness) | 0.9063 | 0.7436 | No — still `emergency`, still accepted |
| "اذني توجعني شوي من امس" (minor ear pain) | 0.7969 | 0.655 | No — still `emergency`, still accepted |
| "صوتي بح وحلقي يوجعني" (hoarse voice) | 0.4372, correctly rejected | 0.7131, now accepted | **Worse** — this one regressed |
| "ابني عنده حرارة بسيطة" (mild child fever) | — | 0.8169 | No — still `emergency`, still accepted |

18 contrastive samples measurably softened confidence on most repro phrases and fully fixed one, but didn't flip the argmax for the rest, and introduced one new false positive. **Confidence distributions for genuine emergencies (0.79–0.91) and this mild false-positive case (0.82) now overlap** — there is no threshold that cleanly separates them without risking rejecting a real emergency. Raising `emergency`'s acceptance threshold was considered and explicitly not done for this reason; the asymmetric cost (a missed real emergency is far worse than an unnecessary "call 997" for an earache) argues for leaving the conservative low threshold in place rather than chasing a cleaner separation via threshold tuning.

Real fix would need meaningfully more contrastive samples (well beyond 18) and probably another retrain — flagged as follow-up work, not done automatically given the safety tradeoff involved.
