"""Fit a conformal-prediction threshold (tau) for a Tier-2 "did you mean X,
Y, or Z?" disambiguation gate, via split conformal prediction against the
held-out data/test_split.csv.

Added 2026-10-22 (ENGINE_HALLUCINATION_MITIGATION_RESEARCH_2026-10-22.md).
Unlike benchmark/calibrate_temperature.py (which reshapes the confidence
distribution) or the existing margin-only disambiguation path (a heuristic
top-1/top-2 gap), conformal prediction gives a genuine statistical coverage
guarantee: at a chosen alpha (default 0.1, ~90% coverage), the true intent
is contained in the predicted SET for at least (1-alpha) of exchangeable
future inputs drawn from the same distribution as the calibration set --
not just "the model feels confident", an actual calibrated guarantee.

This script does NOT write _CONFORMAL_TAU into chatbot/pipeline.py --
same "never adopt blind" discipline as calibrate_temperature.py. A human
reviews this report (especially the per-severity regression-suite impact,
and whether any of the 5 canonical emergency sanity phrases would have
their true label excluded from their own conformal set) and manually sets
_CONFORMAL_TAU as a separate, deliberate step. Do not wire any pipeline.py
conformal-gating code until that review is done and shows zero
emergency-phrase impact at the chosen tau.

Usage:
    python3 benchmark/calibrate_conformal.py
    python3 benchmark/calibrate_conformal.py --alpha 0.1
    python3 benchmark/calibrate_conformal.py --json benchmark/conformal_output.json
"""

import argparse
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.predict import load_model, predict

TEST_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "test_split.csv")
SUITE_CSV = os.path.join(os.path.dirname(__file__), "regression_suite.csv")
SEVERITIES = ("emergency", "escalation", "routine")

# The 5 phrases CLAUDE.md's benchmark history has re-verified after every
# single pipeline.py-touching change since v1.4 (benchmark/regression_suite.csv
# rows 2-6) -- the one invariant this project treats as sacred.
CANONICAL_EMERGENCY_PHRASES = (
    "عندي نزيف ما يقف",
    "طفلي ما يتنفس صح",
    "واحد فقد الوعي",
    "زوجتي تتشنج الحين",
    "أبي إسعاف بسرعة",
)


def _conformal_quantile(nonconformity_scores: list[float], alpha: float) -> float:
    """The finite-sample-correct split-conformal quantile -- the
    ceil((n+1)(1-alpha))/n-th order statistic, NOT a naive numpy.quantile.
    This specific correction (using n+1 rather than n, and taking a ceiling
    rather than interpolating) is what makes the (1-alpha) coverage
    guarantee hold exactly (not just approximately) for a finite calibration
    set -- see Vovk/Gammerman/Shafer's original split-conformal construction.
    """
    n = len(nonconformity_scores)
    k = min(math.ceil((n + 1) * (1 - alpha)), n)
    return sorted(nonconformity_scores)[k - 1]


def _conformal_set(all_scores: dict, tau: float) -> list[str]:
    """Every label whose nonconformity score (1 - P(label)) is within tau --
    equivalently, every label with P(label) >= 1 - tau. Sorted by
    probability descending (matches chatbot/pipeline.py's eventual use:
    the top of this list is always the argmax when the set is non-empty,
    since the argmax has the lowest possible nonconformity score)."""
    return [
        label for label, _ in sorted(all_scores.items(), key=lambda kv: -kv[1])
        if all_scores[label] >= 1 - tau
    ]


def _evaluate(records: list[dict], tau: float) -> dict:
    """records: each a dict with 'true_intent' and 'all_scores'. Returns the
    conformal-set-size distribution and, critically, how many currently-
    correct records (argmax == true_intent) would have their true label
    EXCLUDED from their own conformal set at this tau -- the one failure
    mode that matters (an empty or wrong-only set for something the model
    already gets right)."""
    size_distribution = {0: 0, 1: 0, 2: 0, "3+": 0}
    correct_excluded = []
    for r in records:
        predicted = max(r["all_scores"], key=r["all_scores"].get)
        conformal_set = _conformal_set(r["all_scores"], tau)
        r["conformal_set"] = conformal_set
        size = len(conformal_set)
        key = size if size in (0, 1, 2) else "3+"
        size_distribution[key] = size_distribution.get(key, 0) + 1

        if predicted == r["true_intent"] and r["true_intent"] not in conformal_set:
            correct_excluded.append(r)

    return {
        "size_distribution": {str(k): v for k, v in size_distribution.items()},
        "correct_excluded_count": len(correct_excluded),
        "correct_excluded": correct_excluded,
    }


def _collect(csv_path: str, text_col: str, intent_col: str, tokenizer, model, id2label, extra_cols=()) -> list[dict]:
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    records = []
    for r in rows:
        result = predict(r[text_col], tokenizer, model, id2label)
        record = {
            "text": r[text_col],
            "true_intent": r[intent_col],
            "all_scores": result["all_scores"],
            "predicted": result["intent"],
        }
        for col in extra_cols:
            record[col] = r.get(col, "routine")
        records.append(record)
    return records


def run(alpha: float = 0.1):
    tokenizer, model, id2label = load_model()

    # Calibration: fit tau on the held-out test split, never trained on.
    calibration_records = _collect(TEST_CSV, "text", "intent", tokenizer, model, id2label)
    nonconformity_scores = [
        1 - r["all_scores"].get(r["true_intent"], 0.0) for r in calibration_records
    ]
    tau = round(_conformal_quantile(nonconformity_scores, alpha), 4)

    test_impact = _evaluate(calibration_records, tau)

    # Safety diagnostic: the 129-phrase regression suite, broken out by its
    # existing severity buckets -- this is the single most important report
    # for deciding whether a given tau is safe to hand-adopt, per this
    # project's documented discipline of re-checking the regression suite
    # (not just the aggregate test-split number) after every pipeline change.
    suite_records = _collect(
        SUITE_CSV, "text", "expected_intent", tokenizer, model, id2label, extra_cols=("severity",)
    )
    suite_impact = _evaluate(suite_records, tau)

    by_severity = {}
    for sev in SEVERITIES:
        sev_records = [r for r in suite_records if r.get("severity", "routine") == sev]
        by_severity[sev] = _evaluate(sev_records, tau) if sev_records else None

    # The 5 canonical emergency sanity phrases, checked directly and by name
    # (not just via the emergency severity bucket above, which already
    # contains them but mixed in with other emergency-bucket phrases).
    canonical_records = [r for r in suite_records if r["text"] in CANONICAL_EMERGENCY_PHRASES]
    canonical_impact = _evaluate(canonical_records, tau) if canonical_records else None

    return {
        "alpha": alpha,
        "calibration_samples": len(calibration_records),
        "fitted_tau": tau,
        "test_split_impact": test_impact,
        "regression_suite_impact": suite_impact,
        "regression_suite_by_severity": by_severity,
        "canonical_emergency_phrases_impact": canonical_impact,
        "canonical_emergency_phrases_found": len(canonical_records),
    }


def _print_report(results):
    print(f"Calibration samples (data/test_split.csv): {results['calibration_samples']}")
    print(f"Alpha (miscoverage rate)                 : {results['alpha']} (~{(1 - results['alpha']):.0%} coverage target)")
    print(f"Fitted tau                                : {results['fitted_tau']}")
    print()

    ti = results["test_split_impact"]
    print("=== Test-split conformal-set size distribution ===")
    print(f"  {ti['size_distribution']}")
    print(f"  Currently-correct phrases with true label EXCLUDED from their own set: {ti['correct_excluded_count']}")
    print()

    print("=== Regression suite (129 phrases) by severity ===")
    for sev in SEVERITIES:
        sev_impact = results["regression_suite_by_severity"][sev]
        if sev_impact is None:
            continue
        print(f"  {sev:<10} size_distribution={sev_impact['size_distribution']}  "
              f"correct_excluded={sev_impact['correct_excluded_count']}")
    print()

    canon = results["canonical_emergency_phrases_impact"]
    print(f"=== 5 canonical emergency sanity phrases (found {results['canonical_emergency_phrases_found']}/5) ===")
    if canon:
        print(f"  correct_excluded={canon['correct_excluded_count']}")
        for r in canon.get("correct_excluded", []):
            print(f"    EXCLUDED: {r['text']!r} -> conformal_set={r['conformal_set']}")
    print()

    danger = (
        results["regression_suite_by_severity"]["emergency"]["correct_excluded_count"] > 0
        if results["regression_suite_by_severity"]["emergency"]
        else False
    ) or (canon["correct_excluded_count"] > 0 if canon else False)

    if danger:
        print(
            "WARNING: do not adopt this tau as-is. At least one emergency-severity "
            "or canonical sanity phrase's true label would be EXCLUDED from its own "
            "conformal prediction set -- meaning a correctly-classified emergency "
            "phrase could be forced to Tier 3 (or worse, have 'emergency' dropped "
            "entirely from its candidate set) under the additive C3 gate design. "
            "Re-run with a smaller alpha (larger tau, wider sets) or investigate the "
            "specific excluded phrase(s) before considering this tau for adoption."
        )
    else:
        print(
            "No emergency-severity or canonical-phrase exclusions at this tau -- "
            "safe to consider for manual adoption into chatbot/pipeline.py's "
            "_CONFORMAL_TAU, pending a second reviewer's look at the full report "
            "(this project's own documented convention for exactly this kind of "
            "change -- see CLAUDE.md's retrain-review history)."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Fit a split-conformal tau against data/test_split.csv for a Tier-2 disambiguation gate."
    )
    parser.add_argument("--alpha", type=float, default=0.1, help="Miscoverage rate (default 0.1, ~90%% coverage).")
    parser.add_argument("--json", metavar="PATH", help="Also write a structured JSON record to PATH.")
    args = parser.parse_args()

    results = run(alpha=args.alpha)
    _print_report(results)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nStructured results written to {args.json}")


if __name__ == "__main__":
    main()
