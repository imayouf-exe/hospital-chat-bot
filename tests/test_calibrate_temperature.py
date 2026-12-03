"""Pure-math unit tests for benchmark/calibrate_temperature.py's helper
functions -- synthetic tensors only, no real model load (that's covered by
manually running the script against the real model/, documented in
CLAUDE.md, not by the fast test suite)."""
import torch

from benchmark.calibrate_temperature import (
    _nll_at_temperature, _below_gate_count, _high_confidence_wrong_count,
)


def test_nll_at_temperature_one_equals_plain_cross_entropy():
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    true_ids = torch.tensor([0, 1])
    expected = torch.nn.functional.cross_entropy(logits, true_ids).item()
    assert abs(_nll_at_temperature(1.0, logits, true_ids) - expected) < 1e-6


def test_nll_at_temperature_lower_t_sharpens_and_helps_already_correct_confident_predictions():
    # A model that's already correct and fairly confident gets an even
    # lower NLL when sharpened (T < 1) -- confirms the direction of the
    # effect the optimizer is searching over.
    logits = torch.tensor([[3.0, 0.0, 0.0]])
    true_ids = torch.tensor([0])
    nll_t1 = _nll_at_temperature(1.0, logits, true_ids)
    nll_sharpened = _nll_at_temperature(0.5, logits, true_ids)
    assert nll_sharpened < nll_t1


def test_below_gate_count_counts_only_correct_predictions_missing_the_gate():
    # Sample 0: correct, high confidence, wide margin -- clears the gate.
    # Sample 1: correct, but confidence below 0.60 -- below-gate.
    # Sample 2: WRONG, high confidence -- not counted (only correct
    # predictions missing the gate count as "below-gate CORRECT").
    probs = torch.tensor([
        [0.90, 0.05, 0.05],
        [0.50, 0.30, 0.20],
        [0.10, 0.85, 0.05],
    ])
    true_ids = torch.tensor([0, 0, 0])
    assert _below_gate_count(probs, true_ids) == 1


def test_below_gate_count_respects_margin_threshold_too():
    # High confidence (0.70 >= 0.60) but a thin margin (0.70 vs 0.65 runner
    # up, margin 0.05 < 0.15) -- correct, but still below-gate on the
    # margin leg of the gate, not just the confidence leg.
    probs = torch.tensor([[0.70, 0.65, 0.0]])
    probs = probs / probs.sum(dim=-1, keepdim=True)
    true_ids = torch.tensor([0])
    assert _below_gate_count(probs, true_ids, threshold=0.60, margin_threshold=0.15) == 1


def test_high_confidence_wrong_count_only_counts_wrong_predictions_above_threshold():
    probs = torch.tensor([
        [0.90, 0.05, 0.05],  # correct, high confidence -- not counted
        [0.05, 0.90, 0.05],  # WRONG (true=0), high confidence -- counted
        [0.40, 0.35, 0.25],  # WRONG (true=0), low confidence -- not counted
    ])
    true_ids = torch.tensor([0, 0, 0])
    assert _high_confidence_wrong_count(probs, true_ids, threshold=0.80) == 1
