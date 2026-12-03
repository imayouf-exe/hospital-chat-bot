"""Run the pinned 129-phrase regression suite against whatever model is
currently loaded from `model/`.

Usage:
    python3 benchmark/regression_check.py
    python3 benchmark/regression_check.py --json benchmark/regression_check_output.json

Always prints the same human-readable report this script has always printed.
`--json PATH` additionally writes a structured record to PATH (not instead of
the printed report -- alongside it) containing, per phrase: text, expected
intent, predicted intent, confidence, margin, severity, whether the
prediction was correct, and whether it cleared the production
confidence/margin acceptance gate (`chatbot/pipeline.py`'s `_tier2_accept`).
Also includes the aggregate pass count/below-gate count and a per-severity
breakdown (emergency/escalation/routine).

`run()` returns the same structured data as a dict and can be imported
directly (e.g. by `benchmark/gate.py`) without shelling out or re-printing.
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chatbot.pipeline import _tier2_accept
from src.predict import load_model, predict

SUITE_CSV = os.path.join(os.path.dirname(__file__), "regression_suite.csv")
SEVERITIES = ("emergency", "escalation", "routine")


def run(tokenizer=None, model=None, id2label=None, suite_csv=SUITE_CSV):
    """Run the regression suite and return a structured results dict.

    Loads the model itself if tokenizer/model/id2label aren't passed in
    (callers that already have a loaded model, e.g. gate.py, can pass them
    to avoid loading the model twice in one process).
    """
    with open(suite_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if tokenizer is None or model is None or id2label is None:
        tokenizer, model, id2label = load_model()

    records = []
    for r in rows:
        text, expected = r["text"], r["expected_intent"]
        severity = r.get("severity", "routine")
        result = predict(text, tokenizer, model, id2label)
        scores = sorted(result["all_scores"].values(), reverse=True)
        margin = round(scores[0] - scores[1], 4)
        predicted = result["intent"]
        confidence = result["confidence"]
        passed = predicted == expected
        accepted = passed and _tier2_accept(predicted, confidence, margin)

        records.append(
            {
                "text": text,
                "expected_intent": expected,
                "predicted_intent": predicted,
                "confidence": confidence,
                "margin": margin,
                "severity": severity,
                "passed": passed,
                "accepted": accepted,
            }
        )

    total = len(records)
    passed_count = sum(1 for r in records if r["passed"])
    below_gate = [r for r in records if r["passed"] and not r["accepted"]]
    failures = [r for r in records if not r["passed"]]

    by_severity = {}
    for sev in SEVERITIES:
        sev_records = [r for r in records if r["severity"] == sev]
        sev_total = len(sev_records)
        sev_passed = sum(1 for r in sev_records if r["passed"])
        sev_below_gate = sum(1 for r in sev_records if r["passed"] and not r["accepted"])
        by_severity[sev] = {
            "total": sev_total,
            "passed": sev_passed,
            "pass_rate": round(sev_passed / sev_total, 4) if sev_total else None,
            "below_gate": sev_below_gate,
        }

    return {
        "total": total,
        "passed": passed_count,
        "pass_rate": round(passed_count / total, 4) if total else None,
        "below_gate_count": len(below_gate),
        "by_severity": by_severity,
        "records": records,
        "failures": failures,
        "below_gate": below_gate,
    }


def _print_report(results):
    total = results["total"]
    passed = results["passed"]
    failures = results["failures"]
    below_gate = results["below_gate"]

    print(f"Regression suite: {passed}/{total} correct ({passed / total:.1%})")
    print(f"Correct but below production acceptance gate: {len(below_gate)}")
    print()

    print("=== By severity ===")
    for sev in SEVERITIES:
        s = results["by_severity"][sev]
        if s["total"] == 0:
            continue
        print(
            f"  {sev:<10} {s['passed']}/{s['total']} correct ({s['pass_rate']:.1%})"
            f"  below-gate: {s['below_gate']}"
        )
    print()

    if failures:
        print(f"=== {len(failures)} MISCLASSIFIED (fail) ===")
        for r in failures:
            print(
                f"  [{r['expected_intent']} -> {r['predicted_intent']}] "
                f"conf={r['confidence']:.3f} margin={r['margin']:.3f} "
                f"severity={r['severity']}  {r['text']}"
            )
        print()

    if below_gate:
        print(f"=== {len(below_gate)} correct but below the 0.60/0.15 gate (falls to Tier 3) ===")
        for r in below_gate:
            print(
                f"  [{r['expected_intent']}] conf={r['confidence']:.3f} "
                f"margin={r['margin']:.3f} severity={r['severity']}  {r['text']}"
            )
        print()

    if not failures:
        print("No misclassifications. Compare this run's counts against the previous")
        print("retrain's regression_check.py output to spot any new below-gate cases.")


def main():
    parser = argparse.ArgumentParser(
        description="Run the pinned regression suite against the current model/."
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        help="Also write a structured JSON record of this run to PATH.",
    )
    args = parser.parse_args()

    results = run()
    _print_report(results)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nStructured results written to {args.json}")


if __name__ == "__main__":
    main()
