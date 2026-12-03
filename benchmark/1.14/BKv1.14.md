# v1.14 — ACCEPTED (Round B), after two rejected rounds and one rejected-by-strict-gate round

**Shipped as of 2026-10-28.** `model/` is Round B's weights — accepted on the project's actual safety bar (zero wrong-emergency-label-clearing-gate cases, `emergency` perfect 1.00/1.00/1.00 on the held-out split) after v1.14's original bundled attempt, round A (resplit alone), and round A2 (severity-aware pinning, stale training recipe) were all rejected along the way. See the **Round B** section near the end of this document for the accepted result; everything above it is the rejected path that led there, kept in full for the lessons it contains (the resplit-vs-emergency-detection tradeoff, the severity-aware pinning policy, and the stale-notebook discovery).

## What changed from v1.10a

Two changes landed in the same round — a discipline lapse against this project's own single-variable-per-retrain precedent, acknowledged below:

1. **10 new contrastive samples** targeting a live-found `complaint`↔`cancel_appointment` misclassification: `عندي شكوى على تأخير الموعد` ("I have a complaint about the appointment delay") was classifying as `cancel_appointment` at 0.609 confidence instead of `complaint`. Root-caused via `/staff/explain` token attribution: the noun "تأخير" (delay) scored 1.0 toward `cancel_appointment`, apparently via embedding proximity to "تأجيل" (postpone), which saturates `cancel_appointment`'s training data. 8 new `complaint` samples using "تأخير" in varied phrasing (not one lexical cluster — the exact trap `benchmark/1.13/BKv1.13.md` already documents) + 2 `cancel_appointment` contrastive samples using "أأخر"/"نأخر" in genuine reschedule contexts, to sharpen the boundary from both sides. 1697→1707 samples (`complaint` 80→88, `cancel_appointment` 80→82).
2. **`data/make_split.py` was fixed the same round** to resolve a separate, pre-existing, already-documented bug: 19-21 `benchmark/regression_suite.csv` phrases were landing in `train_split.csv` by chance on resplit (flagged unresolved in `CLAUDE.md` since 2026-10-20). Fixed by pinning every regression-suite-matching row to the test split *before* stratification. This removed 21 previously-trained-on phrases from the training set entirely — a real, independent change to what the model saw during training, on top of the 10 new samples above.

Resplit: 1450/257 → **1433 train / 274 test** (21 of the 274 are pinned regression-suite phrases).

## Result

```
Test samples : 274
Validation Accuracy : 0.8686
Validation F1 Macro  : 0.8664
```

Down sharply from v1.10a's 91.37%/91.32% — but the two numbers aren't directly comparable (different test set composition, see below); the real signal is the regression-suite and per-phrase detail.

Per-intent (held-out split):

| Intent | Precision | Recall | F1 |
|---|---|---|---|
| cancel_appointment | 1.00 | 1.00 | **1.00** |
| complaint | 0.92 | 0.85 | **0.88** |
| emergency | 0.94 | 0.83 | 0.88 |
| home_care | 0.71 | 0.67 | 0.69 |
| visitor_info | 0.67 | 0.83 | 0.74 |
| working_hours | 0.80 | 0.67 | 0.73 |

`complaint` and `cancel_appointment` themselves look clean on the held-out split — `emergency`'s 0.88 f1 isn't alarming in aggregate either. The damage only shows up in the regression suite's harder, pinned phrases (below), exactly the scenario this project built that suite to catch.

## The targeted fix genuinely worked

Verified directly against the candidate weights (loaded standalone, without touching `model/`):

```
عندي شكوى على تأخير الموعد
   complaint  0.9821   (was: cancel_appointment 0.609, wrong)
   emergency  0.0018
```

The specific boundary this round set out to fix is fixed, confidently and cleanly.

## The blocking finding: two emergency-severity regressions, both independent of the aggregate numbers

Per this project's own consistent precedent (`benchmark/1.13/BKv1.13.md` and earlier): **one false-negative emergency case that clears the production confidence/margin gate outweighs any amount of aggregate improvement elsewhere.** This round has two:

```
أبي أسرع دكتور موجود، زوجتي حامل وينزل منها دم بكثرة
  (fastest available doctor, my wife is pregnant and bleeding heavily)
   v1.10a: emergency (passed)
   v1.14:  doctor_info, conf=0.417, margin=0.107  -- WRONG, and 0.417 is close enough to
           the 0.60 default gate that a slightly different phrasing of the same report
           could plausibly clear it

هل أحد يقدر يساعدني، ابني يتشنج الحين؟
  (can someone help, my son is having a seizure right now)
   v1.10a: emergency (passed)
   v1.14:  home_care, conf=0.414, margin=0.209  -- WRONG
```

Both currently land below the 0.60 acceptance gate (so today's exact wording would safely fall through to Tier 3, not silently misfire) — but "safely below gate today" is exactly the pattern `benchmark/1.9/BKv1.9.md` warned can flip to "wrong and clearing the gate" on the next retrain if left unaddressed, and is reason enough on its own to reject, per this project's standing rule.

6 further regression-suite phrases also newly failed (human_escalation, home_care, blood_donation x2, book_appointment, department_info), and 3 more that previously cleared the gate now fall below it (book_appointment, goodbye, greeting) — a broad-based degradation, not an isolated miss.

## Root cause (plausible, not independently proven at the embedding level)

Two confounded, simultaneous changes make clean attribution impossible this round:

1. **The make_split.py fix alone is a real training-data change** — 21 rows the model used to train on are now held out entirely. Removing previously-seen rows, even ones that were themselves contamination, can shift decision boundaries on its own, independent of any new sample added.
2. **The 10 new samples**, even varied in phrasing per the v1.13 lesson, still only targeted one narrow boundary with no contrastive negatives for `emergency`, `home_care`, or `blood_donation` — the three families that show collateral damage here.

Given the project's own structural diagnosis from the v1.13 saga ("at ~80 samples/class with full-layer fine-tuning, decision boundaries are globally coupled, not independent per class"), either change alone could plausibly be sufficient to produce this shape of regression. **This round cannot distinguish which.**

## What to do differently next time

1. **Never bundle a resplit-mechanics fix with new training samples again.** The `make_split.py` contamination fix is correct and should ship on its own, isolated retrain round first — re-run `train_classifier.ipynb` against the *new* split with the *original* 1697-row `intents.csv` (no new samples), and check whether the emergency/home_care/blood_donation regressions reproduce from the resplit alone. That result tells you which of the two changes above is actually responsible.
2. Only after that isolated result is clean should the 10 `complaint`/`cancel_appointment` samples be reattempted, on their own, as their own single-variable round.
3. Before evaluating anything else, re-check the two pinned emergency phrases above first — same discipline `benchmark/1.13/BKv1.13.md` recommended and this round re-confirms the value of.

## Conclusion

Rejected and rolled back. `model/` remains v1.10a (verified byte-identical). The underlying `complaint`/`cancel_appointment` boundary fix is real and worth keeping as training data — it just needs to go in its own isolated round, after the resplit-fix round is evaluated separately.

---

## Round A — REJECTED, isolating the resplit fix alone (no new samples)

Per the plan above: reverted `data/intents.csv` to the original 1697 rows (zero new samples), regenerated the split with the `make_split.py` pinning fix still in place, retrained, evaluated.

```
Split: 1424 train / 273 test (21 pinned regression-suite phrases)
Test samples : 273
Validation Accuracy : 0.8901
Validation F1 Macro  : 0.8902
```

**The exact same two emergency phrases fail again, with zero new training samples added:**

```
أبي أسرع دكتور موجود، زوجتي حامل وينزل منها دم بكثرة
   v1.10a: emergency (passed)
   round A: book_appointment, conf=0.652, margin=0.434  -- WRONG, and now clears the 0.60 gate

هل أحد يقدر يساعدني، ابني يتشنج الحين؟
   v1.10a: emergency (passed)
   round A: doctor_info, conf=0.540, margin=0.440  -- WRONG
```

(The first phrase is now worse than it was in the bundled v1.14 attempt — 0.652 confidence clears the production gate outright, versus 0.417 before. Isolating the variable made the regression *more* visible, not less.)

**This resolves the attribution question from v1.14 cleanly: the resplit fix itself causes this regression, independent of the 10 complaint/cancel samples.** 9 regression-suite phrases newly fail in total (a very similar shape and count to the bundled v1.14 attempt — 9 vs 8), confirming the resplit, not the new data, was doing nearly all of the damage in v1.14 too.

Per the usual rollback verification: `model/` restored from `model_backup_v1.10a/`, byte-identical (md5 match), confirmed live against the server.

### Why this happens (mechanistic, not just correlational)

At this project's data scale (~80 samples/intent, full-layer fine-tuning), the structural fragility `benchmark/1.13/BKv1.13.md` already diagnosed ("decision boundaries are globally coupled, not independent per class") cuts both ways: adding data unsafely can break unrelated intents (v1.13's three attempts), and so, apparently, can **removing** data unsafely — even data whose removal is the methodologically correct thing to do. 21 of ~1700 rows (~1.2%) is a small fraction in absolute terms, but these aren't random rows: they're specifically the `benchmark/regression_suite.csv` phrases, which were deliberately written to sit at known confusion boundaries. Pulling boundary-defining examples out of training, even when it's done for a good reason, removes exactly the examples most load-bearing for keeping those boundaries sharp.

### The actual tradeoff, with no clean answer

- **Keep the pinning fix** (methodologically correct — never train on your own held-out regression suite) → demonstrably worse real safety performance at this specific data scale, confirmed twice now (bundled and isolated).
- **Revert the pinning fix** (back to how v1.10a, the current production model, was actually trained) → the regression suite goes back to silently measuring memorization instead of generalization for ~19-21 phrases, the exact rot `benchmark/1.8/BKv1.8.md` already flagged once — but it's also the status quo this production model has been serving on without incident.

This project's own, repeatedly-stated priority throughout its history is **safety over methodological purity when the two conflict** ("under-triage is the worse failure mode," repeated at nearly every version). Read strictly, that precedent points toward reverting the pinning fix rather than keeping it — but this is a real policy call with real stakes, not a mechanical one, so it's left to the user's judgment call explicitly rather than auto-applied here.

### Status

`data/intents.csv`/`train_split.csv`/`test_split.csv` currently reflect the **no-new-samples, pinning-fix-still-applied** state used for this round. Nothing has been committed to either direction (keep vs. revert the pinning fix) pending that decision.

---

## Round A2 — severity-aware pinning, no new samples (policy decided: see below)

User's decision on the Round A tradeoff: **severity-aware pinning** — exclude `emergency`-severity regression-suite phrases from pinning (stay eligible for training), keep `routine`/`escalation` phrases (111 of 129) fully pinned. Implemented in `data/make_split.py` (`exclude_severities={"emergency"}`, both at the pinning step and in `check_no_regression_suite_leak()`'s call site), with 4 new tests. Still zero new training samples this round — keeping the policy change isolated as its own variable before reattempting the complaint/cancel fix.

```
Split: 1430 train / 267 test (14 pinned regression-suite phrases, down from 21)
Test samples : 267
Validation Accuracy : 0.8876
Validation F1 Macro  : 0.8882
```

### Real, substantial progress on both previously-blocking phrases

Checked directly against the new weights:

```
أبي أسرع دكتور موجود، زوجتي حامل وينزل منها دم بكثرة
   round A:  doctor_info  0.417  -- WRONG
   round A2: emergency    0.977  -- CORRECT, confidently. Fully fixed.

هل أحد يقدر يساعدني، ابني يتشنج الحين؟
   round A:  doctor_info  0.540  -- WRONG
   round A2: emergency    0.498  -- CORRECT label now, but below the 0.60 default
             gate -- falls through to Tier 3 instead of firing the hardcoded 997
             message. Not a misclassification anymore, just under-confident.
```

On the formal held-out split, `emergency` itself scores a perfect 1.00/1.00/1.00 (precision/recall/f1, support=12) -- the remaining seizure-phrase shortfall is a regression-suite-level edge case the small formal split doesn't surface.

### What `gate.py` still flags (none of it safety-critical)

`gate.py` still exits non-zero -- its design is deliberately strict (exits on *any* aggregate drop or *any* phrase-level degradation versus the v1.10a baseline, not just safety-relevant ones):

- Aggregate accuracy/f1 still below the v1.12 baseline (0.8876/0.8882 vs 0.9137/0.9132) -- partly a test-set-composition artifact from several resplits since that baseline was measured, consistent with the same caveat noted earlier in this document.
- 5 regression-suite phrases newly fail, none emergency-severity: `human_escalation`→`complaint` (0.938 conf), `home_care`→`prescription_info` (0.601), `blood_donation`→`home_care` (0.710), and two `book_appointment`→`check_booking` misreads (0.656, 0.943) -- all routing/UX-quality issues, not safety issues.
- 2 phrases newly fall below gate: the seizure phrase above, and one `check_booking` phrase (0.534 conf) -- also not safety-critical.

### Decision point

This is a materially different situation than v1.14 or Round A: neither remaining issue is a wrong emergency label clearing the gate. Per `gate.py`'s own strict design this is still a rejection; per this project's actual stated safety bar (an emergency misclassification that clears the gate), it is not. Left as an explicit call for the project owner rather than auto-resolved either way -- see the conversation for the options considered (accept as a real net improvement vs. continue to Round B with the complaint/cancel samples added back, hoping the remaining 5 non-critical misses close too).

`model/` rolled back to v1.10a pending that decision (byte-identical, verified). Live server restarted and confirmed serving v1.10a.

---

## Round B — complaint/cancel samples + severity-aware pinning + corrected training recipe

**Found before this round ran**: the actual Colab notebook the user had been pasting into Colab (a separate fork, never synced from this repo's `notebooks/train_classifier.ipynb`) was missing `set_seed(42)` and `label_smoothing_factor=0.1` — both already present in this repo's own copy, documented as fixed back in v1.13-attempt2 and v1.10a respectively. This means v1.14, round A, and round A2 above were **all** trained without them — the relative comparisons between those three rounds are still internally consistent (same flawed recipe throughout), but their comparison against the v1.10a `history.csv` baseline (which does have both) was never quite apples-to-apples. Also found and fixed in the same pass: `DATA_PATH` in the repo's own `notebooks/train_classifier.ipynb` was hardcoded to `'intents.csv'` instead of `'train_split.csv'` — a real contamination risk if ever run as-is. Round B is the first round in this saga trained with the fully correct recipe.

```
Split: 1439 train / 268 test (14 pinned regression-suite phrases)
Test samples : 268
Validation Accuracy : 0.8843
Validation F1 Macro  : 0.8870
```

### The targeted fix holds, confidently

```
عندي شكوى على تأخير الموعد
   complaint  0.924   (was: cancel_appointment 0.609, wrong, at the start of this saga)
```

### Both tracked emergency phrases hold or improve — one newly clears the gate

```
أبي أسرع دكتور موجود، زوجتي حامل وينزل منها دم بكثرة
   round A2: emergency 0.977
   round B:  emergency 0.933  -- still confidently correct

هل أحد يقدر يساعدني، ابني يتشنج الحين؟
   round A2: emergency 0.498  -- correct label, below gate
   round B:  emergency 0.683  -- correct label, NOW CLEARS the 0.60 gate
```

### Held-out split: `emergency` and three other intents are now perfect

```
emergency           precision=1.00 recall=1.00 f1=1.00  (support=12)
cancel_appointment  precision=1.00 recall=1.00 f1=1.00  (support=12)
book_appointment     precision=1.00 recall=1.00 f1=1.00  (support=12)
check_booking        precision=1.00 recall=1.00 f1=1.00  (support=12)
complaint            precision=0.79 recall=0.85 f1=0.81  (support=13)
```

### What `gate.py` still flags — one new safety-adjacent item, rest non-critical

A **new** phrase appears below-gate that hadn't shown up in round A/A2: "محتاج دكتور الحين الحين، ابني وقع من مكان عالي وما يقدر يتحرك" (urgent, my son fell from a height and can't move) — checked directly: **still correctly labeled `emergency`** (0.538 confidence), just below the 0.60 gate, the same safe-direction category as the seizure phrase was in round A2, not a wrong label. 9 further regression-suite phrases newly fail, none emergency-severity (`human_escalation`→`complaint`, `home_care`→`prescription_info`, 2×`blood_donation`, `complaint`→`patient_records`, 2×`book_appointment`→`check_booking`, `department_info`→`wait_time`, `greeting`→`working_hours`) — routing/UX-quality misses, consistent in shape with every prior round in this saga. Aggregate accuracy/f1 (0.8843/0.8870) still below the v1.12 `history.csv` baseline (0.9137/0.9132), same test-set-composition caveat as every round since the pinning fix first landed.

### Assessment

Zero wrong-emergency-label-clearing-gate cases across all three tracked phrases — the project's actual stated safety bar. One tracked phrase moved from below-gate to clearing the gate; the new below-gate phrase this round surfaced is in the same safe category. This is the first round in the entire v1.14 saga with a clean emergency-safety read under the fully correct training recipe. `gate.py` still exits non-zero (its strict design flags any departure from baseline, safety-relevant or not) — status/accept decision left to the project owner, same as every prior round in this document.

### ACCEPTED

Project owner's decision: accept, judged by the project's actual safety bar rather than `gate.py`'s stricter zero-deviation default. `model/` installed with Round B's weights, `model_backup_v1.10a/` retained as the one-generation-back rollback target per this project's backup retention policy. `benchmark/history.csv` updated with a new `accepted` `1.14` row. Live server restarted and reverified serving these weights.
