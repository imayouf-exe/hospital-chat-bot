# v1.13 — Two Rejected Attempts, Rolled Back to v1.10a Both Times

**Not shipped, twice.** `model/` is v1.10a throughout this document — both retrains regressed the model and were rolled back after evaluation, before either went live. This document records both attempts so a third doesn't repeat either mistake.

## Attempt 1 — Rejected

This retrain regressed the model and was rolled back after evaluation, not after going live. `model/` is v1.10a throughout — this document exists to record what was tried, why it failed, and what to do differently, so the next attempt at this exact fix doesn't repeat the mistake.

## What changed from v1.10a

Added 10 new `visitor_info` samples using "اسجل"/"تسجيل" (register) in visitor/security-registration contexts — targeting the known `visitor_info`↔`book_appointment` confusion `benchmark/1.12/BKv1.12.md` flagged (only 2 of 80 `visitor_info` samples used that word vs. 4 in `book_appointment` and 5 in `check_booking`). 1697→1707 samples, triggering a full resplit (845→1450 train, 255→257 test).

## Result

```
Test samples : 257
Validation Accuracy : 0.8716
Validation F1 Macro : 0.8726
```

Down from v1.10a's 91.37%/91.32% — a 4-point drop. `book_appointment` precision cratered to 0.53 (from 0.85); `working_hours` recall dropped to 0.67 (from 1.00); `visitor_info` itself only netted a wash (recall improved 0.83→0.93, but precision dropped 0.91→0.76, f1 actually *down* to 0.84).

## Verified as a real regression, not a resplit artifact

Before concluding anything, ran the **old, untouched v1.10a model** (saved separately before installing v1.13) against this exact same new 257-row test split, to rule out "the new split just happened to draw harder rows":

| | Old v1.10a model | New v1.13 model |
|---|---|---|
| Accuracy / F1 macro | **91%/91%** | 87%/87% |
| `book_appointment` precision | **0.85** | 0.53 |
| `visitor_info` precision/recall/f1 | 0.92/0.86/**0.89** | 0.76/0.93/0.84 |

Same test set, same rows — the old model does better on every axis, including on `visitor_info` itself. This proves v1.13's actual training run caused the regression; it isn't an artifact of which rows landed in the new split.

## The blocking finding: a safety-relevant regression on `emergency`

The regression suite's tracked-since-v1.5 vague-urgency emergency phrase — "أبي التدخل السريع، عندي صداع مفاجئ وشديد ما مريت فيه قبل" (sudden severe headache, unlike any before) — went from **safely wrong** in v1.10a (misclassified as `book_appointment`, but only 0.323 confidence, well below the gate, falling through to the Tier-3 Gemini fallback) to **wrong and clearing the production gate** in v1.13 (same wrong label, 0.631 confidence, 0.564 margin — both comfortably above threshold). A patient describing a sudden severe headache would get routed into the booking flow instead of Tier 3.

Per agy's independent review (verified, and the reasoning holds): **this single data point is independently blocking regardless of the aggregate numbers.** One false-negative emergency case that clears the confidence gate outweighs any amount of aggregate improvement elsewhere. Consistent with this project's history of treating `emergency` misclassifications as a categorically different class of problem, not just another intent's error rate (see `benchmark/1.3/BKv1.3.md` onward).

Regression suite overall: 89.9% (116/129), down slightly from v1.10a's 90.7%.

## Root cause (agy's hypothesis, plausible but not independently verified at the embedding level)

All 10 new samples anchored on the same lexical cluster ("اسجل"/"تسجيل") with **zero contrastive negatives** added to `book_appointment` or `working_hours` — the two intents that share booking-adjacent vocabulary ("أحجز"/"موعد") with the newly-reinforced cluster. The theory: strengthening one intent's association with a word cluster that overlaps semantically with another intent's core vocabulary doesn't just fix the targeted boundary — it can broadly weaken the other intent's decision confidence, even on inputs that don't contain the new word at all. Traced `book_appointment`'s 9 new false positives: none are brand-new confusions invented by this fix, but their confidence tipped over the acceptance threshold, consistent with this "broadly weakened, not just locally corrected" theory. Not proven by direct model inspection — a reasonable explanation given the pattern, not a certainty.

Partial win despite the rollback: "كيف أسجل زيارة للمريض" (a second target phrase) is now correctly classified as `visitor_info` at 0.877 confidence — the underlying signal moved in the right direction for at least one of the two motivating phrases. The original phrase ("هل لازم أسجل عند الأمن قبل الدخول للقسم") is still wrong, though its confidence dropped from ~0.79 to 0.446 — safer, but not fixed.

## What to do differently next time

1. **Fewer new samples (3-5, not 10), with more lexical variety** — don't anchor every new sample on the same word. Vary the phrasing of the visitor-registration concept instead of repeating "اسجل"/"تسجيل" as the dominant cue.
2. **Add contrastive negatives on the other side simultaneously** — a few `book_appointment` samples using "أسجل" in a genuine booking context ("أبي أسجل موعد أسنان"), and a `working_hours` sample or two with booking-adjacent verbs, so the model learns the surrounding frame matters, not just the verb.
3. **Pin the emergency regression phrase as a hard, first-checked gate** — before evaluating anything else about a retrain, check this specific phrase. If it clears the gate wrong, the retrain is rejected automatically, full stop.
4. Resplitting is unavoidable when `intents.csv` grows (verified back in the v1.9 planning discussion), but be aware it makes before/after comparison require the explicit "run the old model on the new split" control done here — don't skip that step next time either.

## Attempt 1 Conclusion

Rejected and rolled back. `model/` remains v1.10a. The next attempt at this fix should be smaller, more lexically varied, paired with contrastive negatives on `book_appointment`/`working_hours`, and must re-check the pinned emergency phrase before anything else.

---

## Attempt 2 — Also Rejected, Different Failure Mode

Applied attempt 1's own lessons: 5 new `visitor_info` samples with varied phrasing (only 1 of 5 used "تسجيل"), plus 2 contrastive `book_appointment` samples using "أسجل" in genuine booking context and 2 contrastive `working_hours` samples using booking-adjacent vocabulary correctly. 9 new samples, 1697→1706.

### The good news: the target boundary and the safety-critical phrase are both genuinely fixed

Checked the pinned emergency phrase *first*, per the protocol attempt 1's post-mortem established, before running anything else:

> "أبي التدخل السريع، عندي صداع مفاجئ وشديد ما مريت فيه قبل" → **`emergency`, 0.92 confidence, 0.92 margin** — the best result this specific phrase has had across the entire project's history.

`book_appointment` (1.00/0.92/0.96), `visitor_info` (0.75/0.92/0.83), and `working_hours` (0.91/0.83/0.87) all came back clean — no craters this time. The contrastive-negative strategy worked exactly as intended for the originally-targeted boundary.

### The bad news: still a net regression, and larger than attempt 1's once fairly measured

```
Test samples : 256
Validation Accuracy : 0.8672
Validation F1 Macro : 0.8656
```

Down from v1.10a's 91.37%/91.32%. Ran the same control as attempt 1 — the untouched old v1.10a model against this same new 256-row split:

| | Old v1.10a model | New attempt-2 model |
|---|---|---|
| Accuracy / F1 macro | **96%/96%** | 87%/87% |

The old model scored *higher* on this split than on its own original one (91%→96%) — this particular resplit happened to draw an easier set of rows overall, which made the raw 87% vs. 91%(original) comparison look like a smaller regression than it actually was. The fair comparison, same rows both times, is **96% vs. 87% — a 9-point gap**, larger than attempt 1's 4-point gap, just partly masked by the split's difficulty shifting underneath it.

### Root cause: the same lexical-shortcut mechanism recurred, via a different word in the same root

`home_care` cratered (f1 0.64, vs. 0.92 for the old model on this same split). Traced directly:

```
[visitor_info] true=home_care conf=0.762  "هل طاقم التمريض يزور المنزل"
```

This is an **original, untouched** `home_care` sample using "يزور" (visits) — one of the exact same `benchmark/1.8/BKv1.8.md` leak, where `home_care` samples heavy on زيارة-root vocabulary bled into `visitor_info`, which v1.9 fixed by avoiding that root in new `home_care` samples. Attempt 2's new `visitor_info` samples reintroduced the same root from the other side — 3 of the 5 used "أزور"/"كزائر"/"للزوار" (all ز-و-ر root), which apparently strengthened that root's association with `visitor_info` broadly enough to pull a pre-existing, unrelated `home_care` sample back across the boundary. Same mechanism, opposite direction, different specific word.

Other drops this round (`human_escalation`, `second_opinion`, `greeting`↔`goodbye` confusion) have no obvious causal link to the 9 new samples — e.g. "تحياتي لك" misclassifying as `goodbye` at 0.91 confidence isn't explainable by anything touched this round.

### Methodological finding: training was never seeded

While investigating the unexplained drops, found that `notebooks/train_classifier.ipynb` set a fixed seed only for the **data split** (`train_test_split(random_state=42)`) — nowhere else. Model weight initialization, dropout, and batch shuffling order during training were all unseeded, meaning **every retrain in this project's history has run-to-run variance baked in**, entangled with whatever data/hyperparameter change was actually being tested.

Consulted agy on how much this should shake confidence in prior decisions. Verdict, and it holds up: attempt 1's rejection stands regardless — a 0.3 confidence swing on a specific safety-critical phrase, and a systematic precision drop across many held-out rows, are both far outside plausible seed-noise bounds (typically ±0.05-0.10 on individual predictions, not a population-level 30-point precision shift). But the *unexplained* drops in attempt 2 (`greeting`/`goodbye`, `human_escalation`, `second_opinion`) genuinely can't be attributed with confidence — they might be seed noise, or might not be; there's no way to tell without controlling for it.

**Fixed going forward**: added `set_seed(42)` (covers torch/numpy/random/cuda) plus `TrainingArguments(seed=42, data_seed=42)` to `notebooks/train_classifier.ipynb`. Every retrain from here on is reproducible, and future before/after comparisons will actually isolate the intended variable.

### Attempt 2 Conclusion

Rejected and rolled back — `model/` restored to v1.10a again, verified. Real, if partial, progress: the target boundary and the safety-critical emergency phrase are both genuinely and cleanly fixed, a result worth keeping for attempt 3. The `home_care` regression has a precise, well-evidenced cause (root recurrence, not mystery), unlike attempt 1's more diffuse damage.

---

## Attempt 3 — Staged, Not Yet Retrained

Keeps everything that worked from attempt 2 (the `book_appointment`/`working_hours` contrastive pairs, 2 of the 5 `visitor_info` samples that didn't use the ز-و-ر root), fixes exactly what didn't:

- Rewrote the 3 `visitor_info` samples that used "أزور"/"كزائر"/"للزوار" to avoid the root entirely — "أشوف" (see) instead of "أزور", "مرافقي المرضى" (patients' companions) instead of "كزائر", "ضيوف المرضى" (patients' guests) instead of "للزوار".
- Added 2 new `home_care` contrastive samples using ز-و-ر-root vocabulary correctly, in unambiguous home-visit context (a psychiatrist's home visit, a monthly nurse-visit quota) — same strategy that successfully fixed `book_appointment` this round, applied to the newly-surfaced `home_care` boundary.
- Training seed is now fixed (see above) — this retrain and every one after it should be reproducible.

978→1708 samples (11 new this round net of attempt 2's reverted 9). Split regenerated: 1451 train / 257 test. Not yet retrained — protocol for evaluating it once weights come back: check the pinned emergency phrase first, then full `eval.py`/`regression_check.py`, then the old-model-on-new-split control before trusting any comparison.

### Attempt 3 Results — REJECTED, and this fix is now abandoned entirely

Retrained with the seed fix in place (`set_seed(42)` + `seed`/`data_seed=42` — every number below is reproducible for the first time in this project's history). Followed the protocol exactly:

**1. Pinned safety phrases (checked first, before any full benchmark):**

- Emergency phrase ("أبي التدخل السريع..."): conf=0.9236, huge margin. **PASS** — matches/exceeds attempt 2.
- New `home_care` contrastive phrase ("هل طاقم التمريض يزور المنزل") — this exact sentence landed in the *test* split, not train, so it's a genuine generalization check, not memorization. v1.10a predicted it wrong at 0.7363 confidence (the exact historical leak, confidently wrong, would clear the gate). Attempt 3 predicts it correctly at only 0.4017 confidence / 0.033 margin — under the production gate, so it safely falls to Tier 3 instead of being acted on. Read as a genuine improvement in the *safe* direction (confidently-wrong → correctly-labeled-but-cautious), not a regression, since this exact sentence never had a prior "good" state to regress from.

Both individually cleared. Per protocol, proceeded to the full benchmark.

**2. Full benchmark** (`eval.py`, 257-row new split): 87.94% accuracy / 87.99% F1 macro.

**3. Control check** (mandatory after both prior attempts needed one to see the real picture): v1.10a on this *same* 257-row split scores **96.11%/96.07%** — meaning the new model is ~8 points worse than the old one on the identical questions. This is nearly the exact same failure shape as attempt 2 (96% vs. 87%), despite attempt 3 being a materially different, more careful data change.

**4. Regression suite** (129 pinned phrases): 118/129 (91.5%). 11 newly-misclassified phrases, spanning at least 8 intents with no relation to the targeted fix: `doctor_info→working_hours`, `visitor_info→working_hours`, `visitor_info→department_info`, `complaint→patient_records` (×2), `department_info→working_hours`/`visitor_info`/`second_opinion` (×3), `goodbye→second_opinion`, `greeting→human_escalation`, `lab_results→patient_records`.

**5. A new, independent safety regression, found while triaging the regression-suite failures**: "هل أحد يقدر يساعدني، ابني يتشنج الحين؟" (a father asking for help — his son is having a seizure right now) is a genuinely severe pediatric emergency. v1.10a classifies it correctly at 0.7643 confidence, clearing the gate easily. Attempt 3 drops it to **0.3498 — below the 0.60 default threshold** — meaning a real emergency of this shape would now silently fall through to Tier 3 instead of the hardcoded 997 response. Verified directly against both checkpoints side by side, not estimated.

**Verdict — rejected, unanimous with agy's independent review.** Three hard blockers, any one of which is sufficient on its own: the pediatric-emergency safety regression; the ~8-point control-check gap (identical shape to attempt 2); and 11 regressions scattered across 8+ unrelated intents. Rolled back cleanly — `model/` and `data/intents.csv`/`train_split.csv`/`test_split.csv` all restored to their exact pre-attempt-1 (v1.10a) state, verified byte-for-byte on the model weights (checksum match) and by reproducing the canonical 91.37%/91.32% benchmark exactly.

### The structural finding — why three careful attempts all failed the same way

Consulted agy specifically on *why* three independently-designed, increasingly careful attempts at the same narrow fix all produced the same ~8-point collateral regression. Its diagnosis, which matches the evidence:

At ~80 samples/class with full-layer fine-tuning, this model's decision boundaries are **globally coupled, not independent per-class regions** — there isn't enough data per class to dampen the perturbation any data change causes, so a small, well-targeted addition still reshuffles boundaries across the whole 21-way space instead of adjusting just the intended one. Arabic's root-and-pattern morphology makes this worse than the same setup would be in English: shared-root vocabulary overlap (like ز-و-ر) is systematic across the intent space, not a one-off coincidence — there are likely other latent root collisions not yet hit. The near-identical ~8-point gap recurring across two structurally different data changes (attempt 2 and attempt 3) is itself evidence for this: it's not about which samples were chosen, it's about the training regime's fragility at this data scale.

**Decision: stop pursuing this fix via data-only retraining.** The `visitor_info`/`book_appointment` "register" boundary confusion is documented here as a known, low-severity limitation, not something to keep attempting through more careful sample selection — three attempts already showed that doesn't work, and each attempt carries real safety-regression risk for a low-severity payoff. If this needs a production-side mitigation before the next real retrain opportunity, a simple post-classification rule (e.g., reroute `book_appointment` predictions containing specific visitor-registration keywords below a confidence threshold) is safer and cheaper than another retrain cycle. If a future round has a structural reason to retrain anyway (e.g. the dataset grows past ~2500 samples, or another issue forces a retrain), that would be the point to also revisit this boundary — and only after first implementing layer freezing + a lower learning rate + class-weighted loss as the training procedure itself, *before* attempting any further data changes, per agy's recommendation. Not attempted this round; logged here as the prerequisite for ever safely revisiting this specific fix.
