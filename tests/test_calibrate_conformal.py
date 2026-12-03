"""Pure-math unit tests for benchmark/calibrate_conformal.py's helper
functions -- synthetic data only, no real model load (that's covered by
manually running the script against the real model/, documented in
docs/IMPLEMENTATION_PLAN_2026-10-22.md, not by the fast test suite --
same precedent as tests/test_calibrate_temperature.py)."""
from benchmark.calibrate_conformal import _conformal_quantile, _conformal_set, _evaluate


def test_conformal_quantile_is_the_finite_sample_correct_order_statistic():
    # n=9, alpha=0.1 -> k = ceil(10 * 0.9) = 9 -> the largest (9th) of 9
    # sorted scores, NOT the naive 90th-percentile interpolation.
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert _conformal_quantile(scores, alpha=0.1) == 0.9


def test_conformal_quantile_caps_at_the_largest_available_score():
    # alpha near 0 would mathematically need an order statistic beyond what
    # a small sample has -- must cap at n, not index out of range.
    scores = [0.1, 0.2, 0.3]
    assert _conformal_quantile(scores, alpha=0.01) == 0.3


def test_conformal_quantile_larger_alpha_gives_smaller_tau():
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    tau_strict = _conformal_quantile(scores, alpha=0.5)
    tau_loose = _conformal_quantile(scores, alpha=0.05)
    assert tau_strict < tau_loose


def test_conformal_set_includes_only_labels_clearing_the_threshold():
    all_scores = {"a": 0.70, "b": 0.25, "c": 0.05}
    # tau=0.35 -> threshold is 1-0.35=0.65 -> only "a" (0.70) clears it.
    assert _conformal_set(all_scores, tau=0.35) == ["a"]


def test_conformal_set_sorted_by_probability_descending():
    all_scores = {"low": 0.30, "high": 0.50, "mid": 0.20}
    # tau=0.80 -> threshold 1-0.80=0.20 -> all three clear it.
    assert _conformal_set(all_scores, tau=0.80) == ["high", "low", "mid"]


def test_conformal_set_empty_when_nothing_clears_the_threshold():
    all_scores = {"a": 0.40, "b": 0.35, "c": 0.25}
    # tau=0.1 -> threshold 1-0.1=0.9 -> nothing clears it.
    assert _conformal_set(all_scores, tau=0.1) == []


def test_evaluate_counts_size_distribution_correctly():
    # threshold = 1 - tau = 0.32 throughout.
    records = [
        {"true_intent": "a", "all_scores": {"a": 0.95, "b": 0.03, "c": 0.02}},  # only a clears 0.32 -> size 1
        {"true_intent": "a", "all_scores": {"a": 0.40, "b": 0.35, "c": 0.25}},  # a, b clear -> size 2
        {"true_intent": "a", "all_scores": {"a": 0.34, "b": 0.33, "c": 0.33}},  # all three clear -> size 3+
        {"true_intent": "a", "all_scores": {"a": 0.26, "b": 0.26, "c": 0.24, "d": 0.24}},  # none clears -> size 0
    ]
    result = _evaluate(records, tau=0.68)
    assert result["size_distribution"]["0"] == 1
    assert result["size_distribution"]["1"] == 1
    assert result["size_distribution"]["2"] == 1
    assert result["size_distribution"]["3+"] == 1


def test_evaluate_flags_correct_predictions_excluded_from_their_own_set():
    # A low-confidence but still-correct (argmax) prediction, whose own
    # probability falls below the 1-tau threshold -- the one failure mode
    # the calibration script's report is specifically built to surface.
    records = [
        {"true_intent": "a", "all_scores": {"a": 0.34, "b": 0.33, "c": 0.33}},
    ]
    result = _evaluate(records, tau=0.1)  # threshold 0.9 -- nothing clears it
    assert result["correct_excluded_count"] == 1
    assert result["correct_excluded"][0]["true_intent"] == "a"


def test_evaluate_does_not_flag_wrong_predictions_as_correct_excluded():
    # argmax ("b") != true_intent ("a") -- this is an ordinary
    # misclassification, not the "correct but excluded" failure mode.
    records = [
        {"true_intent": "a", "all_scores": {"a": 0.10, "b": 0.85, "c": 0.05}},
    ]
    result = _evaluate(records, tau=0.1)  # threshold 0.9 -- nothing clears it, set is empty
    assert result["correct_excluded_count"] == 0
