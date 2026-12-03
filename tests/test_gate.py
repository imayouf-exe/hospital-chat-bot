import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmark"))

import gate  # noqa: E402  (benchmark/gate.py)


SAMPLE_TXT = """\
Loading weights: 100%|##########| 201/201 [00:00<00:00, 9189.41it/s]
Regression suite: 2/4 correct (50.0%)
Correct but below production acceptance gate: 1

=== 2 MISCLASSIFIED (fail) ===
  [emergency -> book_appointment] conf=0.323 margin=0.212  phrase one
  [doctor_info -> working_hours] conf=0.536 margin=0.385 severity=routine  phrase two

=== 1 correct but below the 0.60/0.15 gate (falls to Tier 3) ===
  [home_care] conf=0.394 margin=0.069  phrase three

"""


def test_parse_regression_txt_extracts_summary_and_phrases(tmp_path):
    txt_path = tmp_path / "regression_check_output.txt"
    txt_path.write_text(SAMPLE_TXT, encoding="utf-8")

    parsed = gate.parse_regression_txt(str(txt_path))

    assert parsed["pass_count"] == 2
    assert parsed["total"] == 4
    assert parsed["below_gate_count"] == 1

    assert "phrase one" in parsed["failures"]
    assert parsed["failures"]["phrase one"]["expected"] == "emergency"
    assert parsed["failures"]["phrase one"]["predicted"] == "book_appointment"
    assert parsed["failures"]["phrase one"]["confidence"] == 0.323

    # Severity-suffixed lines (new format) parse the same as the old format.
    assert "phrase two" in parsed["failures"]
    assert parsed["failures"]["phrase two"]["predicted"] == "working_hours"

    assert "phrase three" in parsed["below_gate"]
    assert parsed["below_gate"]["phrase three"]["expected"] == "home_care"
    assert "phrase one" not in parsed["below_gate"]
    assert "phrase three" not in parsed["failures"]


def test_parse_real_saved_1_10a_output():
    """Sanity check against the actual saved file on disk (not synthetic) --
    confirms the parser handles the real historical format, not just a
    hand-crafted sample."""
    real_path = os.path.join(
        os.path.dirname(__file__), "..", "benchmark", "1.10a", "regression_check_output.txt"
    )
    parsed = gate.parse_regression_txt(real_path)
    assert parsed["pass_count"] == 117
    assert parsed["total"] == 129
    assert parsed["below_gate_count"] == 8
    assert len(parsed["failures"]) == 12
    assert len(parsed["below_gate"]) == 8


def test_version_sort_key_orders_suffixed_versions_correctly():
    versions = ["1.9", "1.10", "1.10a", "1.11", "1.2", "1.13"]
    ordered = sorted(versions, key=gate._version_sort_key)
    assert ordered == ["1.2", "1.9", "1.10", "1.10a", "1.11", "1.13"]


def _fake_eval(accuracy, f1_macro):
    return {"accuracy": accuracy, "f1_macro": f1_macro}


def _fake_regression(records):
    return {"records": records, "total": len(records), "passed": sum(r["passed"] for r in records)}


def _fake_record(text, intent, passed=True, accepted=True):
    return {
        "text": text,
        "expected_intent": intent,
        "predicted_intent": intent if passed else "other_intent",
        "confidence": 0.9 if accepted else 0.3,
        "margin": 0.5 if accepted else 0.05,
        "passed": passed,
        "accepted": accepted,
    }


def _fake_baseline(accuracy=0.90, f1_macro=0.90, version="1.0", phrase_failures=None, phrase_below_gate=None):
    return {
        "version": version,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "phrase_failures": phrase_failures or {},
        "phrase_below_gate": phrase_below_gate or {},
    }


def test_evaluate_regressions_clean_run_reports_no_problems():
    all_texts = ["a", "b", "c"]
    current = _fake_regression(
        [
            _fake_record("a", "x", passed=True, accepted=True),
            _fake_record("b", "y", passed=True, accepted=True),
            _fake_record("c", "z", passed=True, accepted=False),
        ]
    )
    baseline = _fake_baseline(
        accuracy=0.90,
        f1_macro=0.90,
        phrase_failures={},
        phrase_below_gate={"c": {"expected": "z", "confidence": 0.3, "margin": 0.05}},
    )
    problems = gate.evaluate_regressions(_fake_eval(0.91, 0.91), current, baseline, all_texts)
    assert problems == []


def test_evaluate_regressions_flags_aggregate_accuracy_drop():
    all_texts = ["a"]
    current = _fake_regression([_fake_record("a", "x", passed=True, accepted=True)])
    baseline = _fake_baseline(accuracy=0.95, f1_macro=0.90)
    problems = gate.evaluate_regressions(_fake_eval(0.80, 0.91), current, baseline, all_texts)
    assert any("accuracy dropped" in p for p in problems)


def test_evaluate_regressions_flags_aggregate_f1_drop():
    all_texts = ["a"]
    current = _fake_regression([_fake_record("a", "x", passed=True, accepted=True)])
    baseline = _fake_baseline(accuracy=0.90, f1_macro=0.95)
    problems = gate.evaluate_regressions(_fake_eval(0.91, 0.80), current, baseline, all_texts)
    assert any("f1_macro dropped" in p for p in problems)


def test_evaluate_regressions_flags_previously_passing_now_failing():
    all_texts = ["a", "b"]
    # baseline: both passed, neither in phrase_failures
    baseline = _fake_baseline(phrase_failures={}, phrase_below_gate={})
    current = _fake_regression(
        [
            _fake_record("a", "x", passed=True, accepted=True),
            _fake_record("b", "y", passed=False, accepted=False),  # newly failing
        ]
    )
    problems = gate.evaluate_regressions(_fake_eval(0.91, 0.91), current, baseline, all_texts)
    assert any("newly FAIL" in p for p in problems)
    assert any("phrase b" not in p for p in problems)  # text itself appears, not this literal
    assert any(" b" in p or "  b" in p for p in problems)


def test_evaluate_regressions_flags_previously_accepted_now_below_gate():
    all_texts = ["a"]
    # baseline: "a" passed and was NOT below-gate (i.e. it was accepted)
    baseline = _fake_baseline(phrase_failures={}, phrase_below_gate={})
    current = _fake_regression([_fake_record("a", "x", passed=True, accepted=False)])
    problems = gate.evaluate_regressions(_fake_eval(0.91, 0.91), current, baseline, all_texts)
    assert any("BELOW the" in p for p in problems)


def test_evaluate_regressions_does_not_flag_already_below_gate_phrase_staying_below_gate():
    all_texts = ["a"]
    # baseline: "a" was already below-gate -- staying below-gate is not a NEW regression.
    baseline = _fake_baseline(
        phrase_failures={}, phrase_below_gate={"a": {"expected": "x", "confidence": 0.3, "margin": 0.05}}
    )
    current = _fake_regression([_fake_record("a", "x", passed=True, accepted=False)])
    problems = gate.evaluate_regressions(_fake_eval(0.91, 0.91), current, baseline, all_texts)
    assert problems == []


def test_evaluate_regressions_improvement_is_not_flagged():
    """A phrase that was previously failing or below-gate and is now fully
    accepted should never itself trigger a regression (only NEW failures)."""
    all_texts = ["a", "b"]
    baseline = _fake_baseline(
        phrase_failures={"a": {"expected": "x", "predicted": "y", "confidence": 0.3, "margin": 0.1}},
        phrase_below_gate={"b": {"expected": "z", "confidence": 0.3, "margin": 0.05}},
    )
    current = _fake_regression(
        [
            _fake_record("a", "x", passed=True, accepted=True),
            _fake_record("b", "z", passed=True, accepted=True),
        ]
    )
    problems = gate.evaluate_regressions(_fake_eval(0.95, 0.95), current, baseline, all_texts)
    assert problems == []


def test_append_history_row_writes_expected_row(tmp_path, monkeypatch):
    history_path = tmp_path / "history.csv"
    monkeypatch.setattr(gate, "HISTORY_CSV", str(history_path))

    result = {
        "eval": {"accuracy": 0.9321, "f1_macro": 0.9301},
        "regression": {"passed": 120, "below_gate_count": 5},
    }
    gate.append_history_row(
        result,
        version="1.14",
        model_backup_ref="model_backup_v1.10a",
        dataset_row_count=1800,
        split_seed=42,
        notes="test row",
    )

    with open(history_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    row = rows[0]
    assert row["version"] == "1.14"
    assert row["status"] == "accepted"
    assert row["accuracy"] == "0.9321"
    assert row["f1_macro"] == "0.9301"
    assert row["regression_pass_count"] == "120"
    assert row["regression_below_gate_count"] == "5"
    assert row["model_backup_ref"] == "model_backup_v1.10a"
    assert row["dataset_row_count"] == "1800"
    assert row["split_seed"] == "42"


def test_append_history_row_appends_without_clobbering_existing_rows(tmp_path, monkeypatch):
    history_path = tmp_path / "history.csv"
    monkeypatch.setattr(gate, "HISTORY_CSV", str(history_path))

    result = {"eval": {"accuracy": 0.9, "f1_macro": 0.9}, "regression": {"passed": 100, "below_gate_count": 2}}
    gate.append_history_row(result, version="1.0", model_backup_ref="n/a")
    gate.append_history_row(result, version="1.1", model_backup_ref="n/a")

    with open(history_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert [r["version"] for r in rows] == ["1.0", "1.1"]


def test_most_recent_accepted_row_skips_trailing_rejected_rows():
    history_rows = [
        {"version": "1.10a", "status": "accepted"},
        {"version": "1.13-attempt1", "status": "rejected"},
        {"version": "1.13-attempt2", "status": "rejected"},
        {"version": "1.13-attempt3", "status": "rejected"},
    ]
    row = gate.most_recent_accepted_row(history_rows)
    assert row["version"] == "1.10a"


def test_most_recent_accepted_row_returns_none_when_empty():
    assert gate.most_recent_accepted_row([]) is None
    assert gate.most_recent_accepted_row([{"version": "1.0", "status": "rejected"}]) is None
