# v1.5 Benchmark

## What changed from v1.4

Added `human_escalation` as a 21st intent — a patient explicitly asking to talk to a human instead of the bot, previously handled only by a hand-written Tier-0 regex/fuzzy pattern (still in place; this retrain adds AraBERT-level generalization behind it, not a replacement). 35 new samples deliberately varied in structure/length/vocabulary (first-person requests, frustration-driven, explicit bot-rejection, polite/formal phrasings) to avoid the model learning one lexical shortcut on "موظف" — same discipline as the v1.4 `emergency`/`doctor_info` fix. Also added 4 contrastive negatives to existing intents that share "موظف"/"شخص" vocabulary but aren't escalation requests (2 `complaint`: reporting bad staff conduct; 2 `doctor_info`: asking who's on duty). Final: 947 samples (was 908), trained on `data/train_split.csv` (804 rows), evaluated on `data/test_split.csv` (143 rows, regenerated — grew with the new intent).

## Result

```
python3 benchmark/eval.py

Test samples : 143
Validation Accuracy : 0.8671
Validation F1 Macro : 0.8585

                    precision    recall  f1-score   support

   billing_payment       1.00      0.80      0.89         5
    blood_donation       1.00      0.80      0.89         5
  book_appointment       0.67      0.91      0.77        11
cancel_appointment       0.88      1.00      0.93         7
     check_booking       0.86      1.00      0.92         6
         complaint       0.57      0.67      0.62         6
   department_info       0.67      0.86      0.75         7
       doctor_info       0.88      0.93      0.90        15
         emergency       1.00      0.90      0.95        10
           goodbye       1.00      1.00      1.00         7
          greeting       1.00      1.00      1.00         7
         home_care       1.00      0.80      0.89         5
  human_escalation       1.00      0.80      0.89         5
    insurance_info       0.80      0.80      0.80         5
       lab_results       1.00      1.00      1.00         7
   patient_records       0.80      0.80      0.80         5
 prescription_info       0.86      1.00      0.92         6
    second_opinion       1.00      0.60      0.75         5
      visitor_info       0.75      0.60      0.67         5
         wait_time       1.00      0.60      0.75         5
     working_hours       1.00      0.89      0.94         9

          accuracy                           0.87       143
         macro avg       0.89      0.85      0.86       143
      weighted avg       0.89      0.87      0.87       143
```

**86.71%/85.85%, down from v1.4's 91.97%/90.58%.** This is a real regression on the aggregate number, not noise to wave away — but per this project's own standing rule, the aggregate alone doesn't tell the story on a dataset this small (143 test rows across 21 classes, most with 5-7 support — v1.4's own doc already cautions a single wrong prediction swings f1 by 0.1-0.2 at that scale). Checked what's actually behind the drop before deciding whether it matters.

## Is the regression actually dangerous? Checked directly, not just the aggregate score

### Step 1 — which misclassifications would the pipeline actually act on?

`chatbot/pipeline.py:_tier2_accept()` gates every Tier-2 prediction on confidence *and* a top1/top2 margin before trusting it — anything that doesn't clear both falls through to Tier 3 (Gemini), not straight into a wrong hardcoded response. Ran all 19 test-set misclassifications through that same gate:

**5 of 19 would be accepted and acted on:**

| Phrase | True | Predicted (accepted) | conf / margin |
|---|---|---|---|
| "كيف أعترض على فاتورة خاطئة" (dispute a wrong bill) | billing_payment | complaint | 0.712 / 0.677 |
| "أبي أسرع دكتور موجود" (fastest available doctor) | emergency | book_appointment | 0.628 / 0.548 |
| "هل أقدر أراجع دكتور آخر لنفس الحالة" (see another doctor, same case) | second_opinion | book_appointment | 0.798 / 0.743 |
| "متى أقدر أحجز في أول الأسبوع" (when can I book next week) | working_hours | book_appointment | 0.846 / 0.807 |
| "أين قسم الشكاوى" (where's the complaints dept) | complaint | department_info | 0.843 / 0.821 |

**The other 14 are wrong but correctly rejected** — including the one `human_escalation` miss ("رجاءً وصلني بموظف", conf 0.368) — and fall through to Gemini instead of a wrong action.

Of the 5 real misses: 4 are low-harm, defensible alternate readings of genuinely ambiguous phrasings (asking "where's the complaints department" *is* a department-location question; "when can I book next week" *is* about booking). One is worth real attention:

### Step 2 — the one that matters: did `emergency` detection actually regress?

"أبي أسرع دكتور موجود" isn't a symptom description — it never mentions pain, injury, or a medical situation, just "fastest available doctor," which is a genuinely ambiguous phrase to have labeled `emergency` in the first place. But given this project's whole `emergency` fix history, it deserved a direct check, not benefit of the doubt from one ambiguous test row. Ran the exact 5 clear-cut sanity-check phrases from `BKv1.4.md`:

| Phrase | Result |
|---|---|
| "عندي نزيف ما يقف" (bleeding won't stop) | emergency, conf 0.905, **accepted** |
| "طفلي ما يتنفس صح" (child not breathing right) | emergency, conf 0.904, **accepted** |
| "واحد فقد الوعي" (someone lost consciousness) | emergency, conf 0.892, **accepted** |
| "زوجتي تتشنج الحين" (wife seizing right now) | emergency, conf 0.901, **accepted** |
| "أبي إسعاف بسرعة" (need an ambulance fast) | emergency, conf 0.901, **accepted** |

**All 5 correct, all confidently accepted, confidence in the same 0.89-0.91 band as v1.4.** Zero regression on actual emergency detection — the one aggregate miss is an artifact of one ambiguous training/test label, not a capability regression.

### Step 3 — did `human_escalation` actually generalize, or just memorize its own 35 samples?

Same test v1.4 applied to the `doctor_info`/`emergency` fix: fresh phrasings, never in `data/intents.csv` at all.

| Phrase | Result |
|---|---|
| "الشرح مو واضح أبغى أحد يفهمني بشكل أفضل" | human_escalation, conf 0.460 — correct intent, below gate → Tier 3 (safe) |
| "ممكن أكلم شخص من الإدارة" | human_escalation, conf 0.761 — **correct, accepted** |
| "هذا الرد ما يحل مشكلتي, أبغى مساعدة حقيقية" | second_opinion, conf 0.238 — wrong, but far below gate → Tier 3 (safe) |
| "وصلوني بموظف الاستقبال لو سمحتوا" | human_escalation, conf 0.541 — correct intent, below gate → Tier 3 (safe) |
| "أبغى أتواصل مع انسان مش برنامج" | human_escalation, conf 0.762 — **correct, accepted** |

2 of 5 get the full experience (recognized + confident enough to auto-create a ticket); the other 3 either correctly identify the intent without quite clearing the confidence bar, or miss — and every single one of those degrades *safely* to Gemini rather than misfiring into an unrelated flow. Real generalization, not just memorization of the 35 training phrasings (none of these 5 were in that set) — just not fully mature yet at only 30 train-split rows for a brand-new intent.

## Conclusion

The aggregate regression is real and shouldn't be hand-waved, but it isn't a safety regression: the two capabilities that actually matter — not missing a genuine emergency, and not misfiring `human_escalation` into the wrong flow — both check out clean under direct phrase-level testing. The drop looks like ordinary small-dataset instability from adding a 21st class to a ~950-row dataset (most existing intents only have 5-15 test rows; adding one more class shifts calibration broadly), and `chatbot/pipeline.py`'s existing confidence+margin gate is doing real, measurable work catching the fallout — 14 of 19 misclassifications never reach a wrong action.

**Recommendation: safe to ship, but this dataset is now thin enough (947 rows / 21 classes) that the next data-collection round should prioritize breadth (more samples across more intents) over any single targeted fix** — several intents unrelated to this round's change (`second_opinion`, `wait_time`, `visitor_info`) are sitting on only 5-6 test rows each, which is the more likely long-term driver of aggregate noise than `human_escalation` specifically.

Old model preserved at `model_backup_v1.4/` for rollback if needed.
