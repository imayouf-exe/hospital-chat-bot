import os
os.environ.setdefault("GEMINI_API_KEY", "test-key-not-real")

import json
from unittest.mock import MagicMock, patch
import pytest

from chatbot import session_store
from chatbot.escalation_summary import summarize_escalation


def _mock_client(json_text):
    client = MagicMock()
    client.models.generate_content.return_value = MagicMock(text=json_text)
    return client


_VALID_JSON = json.dumps({
    "complaint": "تأخر في الحجز",
    "symptoms": ["صداع"],
    "duration": "يومين",
    "severity": "متوسط",
    "bot_actions_taken": ["اقترح حجز موعد"],
    "unresolved_issues": ["المريض لم يحصل على موعد بعد"],
}, ensure_ascii=False)


def test_summarize_escalation_returns_parsed_json():
    with patch("chatbot.escalation_summary.genai.Client", return_value=_mock_client(_VALID_JSON)):
        result = summarize_escalation("sid-1", "complaint", "عندي شكوى")
    assert result["complaint"] == "تأخر في الحجز"
    assert result["symptoms"] == ["صداع"]


def test_summarize_escalation_uses_json_response_mode():
    client = _mock_client(_VALID_JSON)
    with patch("chatbot.escalation_summary.genai.Client", return_value=client):
        summarize_escalation("sid-2", "complaint", "عندي شكوى")
    kwargs = client.models.generate_content.call_args.kwargs
    assert kwargs["config"].response_mime_type == "application/json"
    assert kwargs["config"].temperature == 0


def test_summarize_escalation_falls_back_gracefully_on_bad_json():
    with patch("chatbot.escalation_summary.genai.Client", return_value=_mock_client("not json at all")):
        result = summarize_escalation("sid-3", "complaint", "عندي شكوى")
    assert "parse_error" in result
    assert result["symptoms"] == []


def test_summarize_escalation_uses_session_history_when_available():
    session_store.add_turn("sid-4", "user", "عندي ألم في المعدة منذ يومين", "complaint")
    session_store.add_turn("sid-4", "bot", "أنصحك بحجز موعد مع طبيب باطني.")
    client = _mock_client(_VALID_JSON)
    try:
        with patch("chatbot.escalation_summary.genai.Client", return_value=client):
            summarize_escalation("sid-4", "complaint", "عندي شكوى")
        contents = client.models.generate_content.call_args.kwargs["contents"]
        assert "ألم في المعدة" in contents
        assert "طبيب باطني" in contents
    finally:
        session_store._sessions.pop("sid-4", None)


def test_summarize_escalation_falls_back_to_message_without_history():
    client = _mock_client(_VALID_JSON)
    with patch("chatbot.escalation_summary.genai.Client", return_value=client):
        summarize_escalation("sid-no-history", "complaint", "لا يوجد سجل محادثة لهذه الجلسة")
    contents = client.models.generate_content.call_args.kwargs["contents"]
    assert "لا يوجد سجل محادثة لهذه الجلسة" in contents


def test_summarize_escalation_raises_without_api_key():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            summarize_escalation("sid-5", "complaint", "عندي شكوى")
