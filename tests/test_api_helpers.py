"""
Exercises api/helpers.py's pure functions directly -- no Flask test client
needed for these.
"""
from api.helpers import (
    reap_stale_rate_attempts,
    _rate_attempts,
    _validate_feedback_meta,
    _csv_sanitize,
)


def test_reap_stale_rate_attempts_removes_only_stale_keys():
    # Security audit finding M4: _rate_attempts never shrinks on its own --
    # an abandoned key lingers for the rest of the process lifetime.
    _rate_attempts.clear()
    now = __import__("time").time()
    _rate_attempts["stale-key"] = [now - 7200]
    _rate_attempts["fresh-key"] = [now]
    removed = reap_stale_rate_attempts(max_idle_seconds=3600)
    assert removed == 1
    assert "stale-key" not in _rate_attempts
    assert "fresh-key" in _rate_attempts
    _rate_attempts.clear()


def test_reap_stale_rate_attempts_removes_empty_lists():
    _rate_attempts.clear()
    _rate_attempts["emptied-key"] = []
    removed = reap_stale_rate_attempts()
    assert removed == 1
    assert "emptied-key" not in _rate_attempts
    _rate_attempts.clear()


def test_validate_feedback_meta_rejects_bad_values():
    result = _validate_feedback_meta({"tier": 99, "intent": "<script>", "confidence": 1.5})
    assert result == {"tier": None, "intent": None, "confidence": None}


def test_validate_feedback_meta_accepts_good_values():
    result = _validate_feedback_meta({"tier": 2, "intent": "greeting", "confidence": 0.87})
    assert result == {"tier": 2, "intent": "greeting", "confidence": 0.87}


def test_validate_feedback_meta_accepts_tier0_only_intents():
    # medication_refill / symptom_triage are legitimate chatbot/pipeline.py
    # intent values that aren't trained AraBERT labels.
    assert _validate_feedback_meta({"intent": "medication_refill"})["intent"] == "medication_refill"
    assert _validate_feedback_meta({"intent": "symptom_triage"})["intent"] == "symptom_triage"


def test_validate_feedback_meta_accepts_none_intent():
    assert _validate_feedback_meta({"tier": 1, "intent": None})["intent"] is None


def test_validate_feedback_meta_rejects_out_of_range_confidence():
    assert _validate_feedback_meta({"confidence": -0.1})["confidence"] is None
    assert _validate_feedback_meta({"confidence": 1.0000001})["confidence"] is None
    assert _validate_feedback_meta({"confidence": "not-a-number"})["confidence"] is None


def test_csv_sanitize_prefixes_dangerous_leading_characters():
    for payload in ("=cmd", "+1+1", "-1-1", "@SUM(1,1)", "\tdanger", "\rdanger"):
        assert _csv_sanitize(payload).startswith("'")


def test_csv_sanitize_leaves_ordinary_text_unchanged():
    assert _csv_sanitize("ابي دكتور عظام") == "ابي دكتور عظام"
    assert _csv_sanitize("hello world") == "hello world"


def test_csv_sanitize_passes_through_non_strings():
    assert _csv_sanitize(None) is None
    assert _csv_sanitize(42) == 42
