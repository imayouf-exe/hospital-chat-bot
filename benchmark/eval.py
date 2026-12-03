"""Evaluate the current model/ against the held-out data/test_split.csv.

Usage:
    python3 benchmark/eval.py
    python3 benchmark/eval.py --json benchmark/eval_output.json

Always prints the same human-readable report this script has always printed
(sample count, accuracy, f1 macro, full sklearn classification_report).
`--json PATH` additionally writes a structured record to PATH (not instead of
the printed report -- alongside it) containing the aggregate accuracy/f1 plus
the full per-class precision/recall/f1/support breakdown.

`run()` returns the same structured data as a dict and can be imported
directly (e.g. by `benchmark/gate.py`) without shelling out or re-printing.
"""

import argparse
import csv
import json
import os
import sys

from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.predict import load_model, predict

TEST_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "test_split.csv")


def run(tokenizer=None, model=None, id2label=None, test_csv=TEST_CSV):
    """Run the held-out eval and return a structured results dict.

    Loads the model itself if tokenizer/model/id2label aren't passed in
    (callers that already have a loaded model, e.g. gate.py, can pass them
    to avoid loading the model twice in one process).
    """
    with open(test_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if tokenizer is None or model is None or id2label is None:
        tokenizer, model, id2label = load_model()

    y_true = [r["intent"] for r in rows]
    y_pred = []
    for r in rows:
        result = predict(r["text"], tokenizer, model, id2label)
        y_pred.append(result["intent"])

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    report_text = classification_report(y_true, y_pred, zero_division=0)
    report_dict = classification_report(y_true, y_pred, zero_division=0, output_dict=True)

    return {
        "test_samples": len(rows),
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_macro, 4),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def _print_report(results):
    print(f"Test samples : {results['test_samples']}")
    print(f"Validation Accuracy : {results['accuracy']:.4f}")
    print(f"Validation F1 Macro : {results['f1_macro']:.4f}")
    print()
    print(results["classification_report_text"])


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the current model/ against data/test_split.csv."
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
