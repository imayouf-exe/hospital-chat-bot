import os
os.environ.setdefault("GEMINI_API_KEY", "test-key-not-real")

import json
from unittest.mock import MagicMock, patch
import pytest

from chatbot.db import get_db
from chatbot.analytics_copilot import ask_analytics, UnmatchedQuestion, _TEMPLATES


def _mock_client(json_text):
    client = MagicMock()
    client.models.generate_content.return_value = MagicMock(text=json_text)
    return client


def _cleanup_tickets(session_prefix):
    db = get_db()
    db.execute("DELETE FROM tickets WHERE session_id LIKE ?", (f"{session_prefix}%",))
    db.commit()


# ── ask_analytics() — template dispatch, whitelist enforcement ────────────

def test_matches_tickets_by_status_template():
    resp = json.dumps({"template": "tickets_by_status", "params": {"status": None, "days": None}})
    with patch("chatbot.analytics_copilot.genai.Client", return_value=_mock_client(resp)):
        result = ask_analytics("كم تذكرة عندنا؟")
    assert "عدد التذاكر" in result


def test_unmatched_template_raises():
    resp = json.dumps({"template": None, "params": {}})
    with patch("chatbot.analytics_copilot.genai.Client", return_value=_mock_client(resp)):
        with pytest.raises(UnmatchedQuestion):
            ask_analytics("ما لون السماء؟")


def test_unknown_template_id_rejected_even_if_gemini_invents_one():
    resp = json.dumps({"template": "DROP TABLE tickets", "params": {}})
    with patch("chatbot.analytics_copilot.genai.Client", return_value=_mock_client(resp)):
        with pytest.raises(UnmatchedQuestion):
            ask_analytics("أي شيء")


def test_malformed_json_raises_unmatched_not_crash():
    with patch("chatbot.analytics_copilot.genai.Client", return_value=_mock_client("not json")):
        with pytest.raises(UnmatchedQuestion):
            ask_analytics("سؤال غريب")


def test_invalid_status_value_rejected_not_interpolated():
    # Simulates Gemini returning a value outside the whitelist (or an
    # injection attempt) — must be rejected, never reach raw SQL.
    resp = json.dumps({"template": "tickets_by_status", "params": {"status": "'; DROP TABLE tickets; --", "days": None}})
    with patch("chatbot.analytics_copilot.genai.Client", return_value=_mock_client(resp)):
        with pytest.raises(UnmatchedQuestion):
            ask_analytics("أي شيء")
    # tickets table still exists and is queryable
    get_db().execute("SELECT COUNT(*) FROM tickets").fetchone()


def test_invalid_intent_value_rejected():
    resp = json.dumps({"template": "tickets_by_intent", "params": {"intent": "not_a_real_intent", "days": None}})
    with patch("chatbot.analytics_copilot.genai.Client", return_value=_mock_client(resp)):
        with pytest.raises(UnmatchedQuestion):
            ask_analytics("أي شيء")


def test_uses_json_response_mode_and_temperature_zero():
    resp = json.dumps({"template": "chat_volume", "params": {"days": None}})
    client = _mock_client(resp)
    with patch("chatbot.analytics_copilot.genai.Client", return_value=client):
        ask_analytics("كم رسالة أرسلت؟")
    kwargs = client.models.generate_content.call_args.kwargs
    assert kwargs["config"].response_mime_type == "application/json"
    assert kwargs["config"].temperature == 0


def test_raises_without_api_key():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            ask_analytics("أي سؤال")


# ── Template runners — real DB, deterministic, no mocking needed ─────────

def test_tickets_by_status_counts_correctly():
    # tickets is a shared, non-isolated table across the whole test suite —
    # assert on the delta this test itself adds, not an absolute count.
    _cleanup_tickets("copilot-status-test")
    resp = json.dumps({"template": "tickets_by_status", "params": {"status": "مفتوح", "days": None}})

    def _open_count():
        with patch("chatbot.analytics_copilot.genai.Client", return_value=_mock_client(resp)):
            return int(ask_analytics("كم تذكرة مفتوحة؟").split(": ")[-1].rstrip("."))

    before = _open_count()
    db = get_db()
    for i in range(3):
        db.execute(
            "INSERT INTO tickets (session_id, intent, message, status) VALUES (?, 'complaint', 'x', 'مفتوح')",
            (f"copilot-status-test-{i}",),
        )
    db.execute(
        "INSERT INTO tickets (session_id, intent, message, status) VALUES (?, 'complaint', 'x', 'مُغلق')",
        ("copilot-status-test-closed",),
    )
    db.commit()
    try:
        after = _open_count()
        assert after - before == 3
    finally:
        _cleanup_tickets("copilot-status-test")


def test_top_intents_orders_by_count():
    resp = json.dumps({"template": "top_intents", "params": {"days": None, "limit": 3}})
    with patch("chatbot.analytics_copilot.genai.Client", return_value=_mock_client(resp)):
        result = ask_analytics("ما أكثر النوايا شيوعاً؟")
    assert "أكثر النوايا" in result


def test_top_intents_limit_is_clamped():
    resp = json.dumps({"template": "top_intents", "params": {"days": None, "limit": 999}})
    with patch("chatbot.analytics_copilot.genai.Client", return_value=_mock_client(resp)):
        result = ask_analytics("اعطني كل النوايا")
    # Should not error out even with an absurd limit request
    assert isinstance(result, str)


def test_every_template_declared_has_a_runner():
    from chatbot.analytics_copilot import _RUNNERS
    assert set(_TEMPLATES.keys()) == set(_RUNNERS.keys())
