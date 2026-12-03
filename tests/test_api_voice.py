"""
Exercises the /chat/voice Flask route via app.test_client(). Transcription
itself is mocked (chatbot/voice.py has its own direct-Gemini test coverage
in test_voice.py) — this file is about the route's request handling:
validation, error mapping, and that a successful transcript actually flows
into the real chat() pipeline.
"""
import io
import uuid
from unittest.mock import patch


def _client():
    from api.app import app
    return app.test_client()


def test_missing_audio_field_rejected():
    c = _client()
    resp = c.post("/chat/voice", data={"session_id": "voice-test"})
    assert resp.status_code == 400


def test_empty_audio_file_rejected():
    c = _client()
    resp = c.post(
        "/chat/voice",
        data={"audio": (io.BytesIO(b""), "empty.wav"), "session_id": "voice-test"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_transcription_failure_returns_502():
    c = _client()
    with patch("api.chat_routes.transcribe_audio", side_effect=Exception("boom")):
        resp = c.post(
            "/chat/voice",
            data={"audio": (io.BytesIO(b"not-real-audio-but-non-empty"), "clip.wav"), "session_id": "voice-test"},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 502


def test_empty_transcript_rejected():
    c = _client()
    with patch("api.chat_routes.transcribe_audio", return_value=""):
        resp = c.post(
            "/chat/voice",
            data={"audio": (io.BytesIO(b"silence-bytes"), "clip.wav"), "session_id": "voice-test"},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 400


def test_successful_transcript_flows_into_chat_pipeline():
    # A brand-new session hits the consent gate first (see test_pipeline.py's
    # consent tests) - consent, then the original message is replayed.
    # Randomized session_id: flow_state is a real, persistent table, not
    # reset between test runs, so a fixed id would inherit consent state
    # from a previous run of this file and silently skip the gate.
    c = _client()
    session_id = f"voice-test-consent-{uuid.uuid4().hex[:8]}"
    with patch("api.chat_routes.transcribe_audio", return_value="مرحبا"):
        c.post(
            "/chat/voice",
            data={"audio": (io.BytesIO(b"greeting-audio-bytes"), "clip.wav"), "session_id": session_id},
            content_type="multipart/form-data",
        )
    with patch("api.chat_routes.transcribe_audio", return_value="أوافق"):
        resp = c.post(
            "/chat/voice",
            data={"audio": (io.BytesIO(b"consent-audio-bytes"), "clip.wav"), "session_id": session_id},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["transcript"] == "أوافق"
    assert data["intent"] == "greeting"
    assert "response" in data
