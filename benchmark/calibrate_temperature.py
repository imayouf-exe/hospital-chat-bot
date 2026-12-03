"""Fit a single temperature scalar T for the Tier-2 classifier's confidence
gate, via post-hoc temperature scaling against the held-out data/test_split.csv.

Added 2026-10-20 (NLU architecture research pass, finding 2). Per
NLU_ARCHITECTURE_RESEARCH_2026-10-20.md: chatbot/pipeline.py's
_INTENT_THRESHOLDS are hand-tuned every retrain by eyeballing the
confidence distribution (v1.11's documented manual process) -- this is a
real, careful process, but it's manual curve-fitting repeated by hand every
time the model's confidence distribution shifts, which CLAUDE.md shows
happens on every retrain. Temperature scaling is the standard, single-
parameter, post-hoc calibration method that fits this exact problem: divide
logits by one scalar T (fit by minimizing NLL on the held-out test split)
before the softmax. It preserves the model's argmax (no accuracy change --
confidence magnitude only) and is cheap to refit after every retrain.

Usage:
    python3 benchmark/calibrate_temperature.py
    python3 benchmark/calibrate_temperature.py --json benchmark/calibration_output.json

Unlike benchmark/eval.py and benchmark/regression_check.py, this needs raw
logits (not just the final softmax probabilities src.predict.predict()
returns), since temperature scaling (softmax(logits / T)) is NOT invariant
to the additive shift that logits are otherwise only defined up to -- so
this script loads the model and runs its own forward passes rather than
reusing predict() directly.
"""

import argparse
import csv
import json
import os
import sys

import torch
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.predict import load_model

TEST_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "test_split.csv")
MAX_LEN = 64


def _collect_logits(tokenizer, model, id2label, test_csv=TEST_CSV):
    with open(test_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    label2id = {v: k for k, v in id2label.items()}
    all_logits = []
    true_ids = []
    for r in rows:
        inputs = tokenizer(
            r["text"], return_tensors="pt", truncation=True, max_length=MAX_LEN,
        )
        with torch.no_grad():
            logits = model(**inputs).logits.squeeze(0)
        all_logits.append(logits)
        true_ids.append(label2id[r["intent"]])

    return torch.stack(all_logits), torch.tensor(true_ids), rows


def _nll_at_temperature(t: float, logits: torch.Tensor, true_ids: torch.Tensor) -> float:
    scaled = logits / t
    log_probs = torch.log_softmax(scaled, dim=-1)
    nll = -log_probs[torch.arange(len(true_ids)), true_ids].mean()
    return nll.item()


def _below_gate_count(probs: torch.Tensor, true_ids: torch.Tensor, threshold: float = 0.60, margin_threshold: float = 0.15) -> int:
    """How many CORRECT predictions would fall below a flat confidence/margin
    gate at this temperature -- the same "correct but below-gate" metric
    CLAUDE.md's own retrain history already tracks by hand every round
    (e.g. v1.10a: "correct-but-below-gate answers rose from 4 to 8"). Uses a
    flat 0.60/0.15 gate rather than chatbot/pipeline.py's actual per-intent
    _INTENT_THRESHOLDS, since this script evaluates the calibration's effect
    on confidence generally, independent of any one retrain's specific
    per-intent overrides."""
    top2 = torch.topk(probs, 2, dim=-1)
    top1_ids = top2.indices[:, 0]
    top1_vals = top2.values[:, 0]
    margins = top2.values[:, 0] - top2.values[:, 1]
    correct = top1_ids == true_ids
    above_gate = (top1_vals >= threshold) & (margins >= margin_threshold)
    return int((correct & ~above_gate).sum().item())


def _high_confidence_wrong_count(probs: torch.Tensor, true_ids: torch.Tensor, threshold: float = 0.80) -> int:
    """How many WRONG predictions clear a high-confidence bar -- the
    "confidently wrong" failure mode CLAUDE.md's v1.9/v1.13 entries both
    independently found (a miss that's wrong AND clears the production
    gate is worse than a miss that's wrong but safely falls to Tier 3)."""
    top1_vals, top1_ids = probs.max(dim=-1)
    wrong = top1_ids != true_ids
    return int((wrong & (top1_vals >= threshold)).sum().item())


def run():
    tokenizer, model, id2label = load_model()
    logits, true_ids, rows = _collect_logits(tokenizer, model, id2label)

    result = minimize_scalar(
        _nll_at_temperature, bounds=(0.3, 5.0), method="bounded",
        args=(logits, true_ids),
    )
    fitted_t = round(result.x, 4)

    probs_before = torch.softmax(logits, dim=-1)
    probs_after = torch.softmax(logits / fitted_t, dim=-1)

    before_argmax = probs_before.argmax(dim=-1)
    after_argmax = probs_after.argmax(dim=-1)
    argmax_unchanged = bool((before_argmax == after_argmax).all())

    return {
        "test_samples": len(rows),
        "fitted_temperature": fitted_t,
        "nll_before": round(_nll_at_temperature(1.0, logits, true_ids), 4),
        "nll_after": round(_nll_at_temperature(fitted_t, logits, true_ids), 4),
        "argmax_unchanged": argmax_unchanged,
        "below_gate_count_before": _below_gate_count(probs_before, true_ids),
        "below_gate_count_after": _below_gate_count(probs_after, true_ids),
        "high_confidence_wrong_before": _high_confidence_wrong_count(probs_before, true_ids),
        "high_confidence_wrong_after": _high_confidence_wrong_count(probs_after, true_ids),
    }


def _print_report(results):
    print(f"Test samples              : {results['test_samples']}")
    print(f"Fitted temperature (T)     : {results['fitted_temperature']}")
    print(f"NLL before / after         : {results['nll_before']} / {results['nll_after']}")
    print(f"Argmax unchanged           : {results['argmax_unchanged']} (must be True -- "
          "temperature scaling must never change which intent is predicted)")
    print(f"Below-gate CORRECT before/after : "
          f"{results['below_gate_count_before']} / {results['below_gate_count_after']}")
    print(f"High-confidence (>=0.80) WRONG before/after : "
          f"{results['high_confidence_wrong_before']} / {results['high_confidence_wrong_after']}")
    print()
    if results["fitted_temperature"] > 1.0:
        print(
            "T > 1.0 softens (flattens) the confidence distribution -- the "
            "model is overconfident relative to its real accuracy, same "
            "finding CLAUDE.md's v1.9 entry already made by hand."
        )
    elif results["fitted_temperature"] < 1.0:
        print("T < 1.0 sharpens the confidence distribution -- the model is underconfident.")
    else:
        print("T == 1.0 -- the model is already well-calibrated, no change needed.")

    print()
    if results["high_confidence_wrong_after"] > results["high_confidence_wrong_before"]:
        print(
            "WARNING: do not adopt this fitted T as-is. It reduces NLL "
            "(better calibration in the aggregate) but INCREASES the "
            "high-confidence-wrong count -- the specific failure mode "
            "label smoothing (v1.10a) was deliberately added to reduce, "
            "and that CLAUDE.md's v1.9/v1.13 entries both independently "
            "flag as the real risk in this domain (a miscalibrated model "
            "that is confidently wrong is worse than one that correctly "
            "signals uncertainty by falling below the gate). Minimizing "
            "held-out NLL is not the same objective as minimizing "
            "confidently-wrong production acceptances -- re-run this "
            "after a future retrain and only adopt T if "
            "high_confidence_wrong_after <= high_confidence_wrong_before."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Fit a temperature scalar against data/test_split.csv for Tier-2's confidence gate."
    )
    parser.add_argument("--json", metavar="PATH", help="Also write a structured JSON record to PATH.")
    args = parser.parse_args()

    results = run()
    _print_report(results)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nStructured results written to {args.json}")


if __name__ == "__main__":
    main()
