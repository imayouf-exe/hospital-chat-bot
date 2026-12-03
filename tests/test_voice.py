from unittest.mock import MagicMock, patch

import chatbot.voice as voice
from chatbot.voice import transcribe_audio


def _mock_model(text):
    model = MagicMock()
    segment = MagicMock(text=text)
    model.transcribe.return_value = ([segment], MagicMock())
    return model


def _reset_singleton():
    voice._model = None


def test_transcribe_returns_stripped_text():
    _reset_singleton()
    with patch("chatbot.voice.WhisperModel", return_value=_mock_model("  أبغى أحجز موعد  ")):
        result = transcribe_audio(b"fake-audio-bytes")
    assert result == "أبغى أحجز موعد"


def test_transcribe_joins_multiple_segments():
    _reset_singleton()
    model = MagicMock()
    segments = [MagicMock(text="أبغى "), MagicMock(text="أحجز موعد")]
    model.transcribe.return_value = (segments, MagicMock())
    with patch("chatbot.voice.WhisperModel", return_value=model):
        result = transcribe_audio(b"fake-audio-bytes")
    assert result == "أبغى أحجز موعد"


def test_transcribe_ignores_mime_type_argument():
    # mime_type is accepted only for call-site compatibility - faster-whisper
    # decodes any container itself, unlike the old Gemini path.
    _reset_singleton()
    with patch("chatbot.voice.WhisperModel", return_value=_mock_model("hello")) as ctor:
        result = transcribe_audio(b"fake-audio-bytes", "audio/mp4")
    assert result == "hello"
    ctor.assert_called_once()


def test_transcribe_loads_model_only_once():
    _reset_singleton()
    with patch("chatbot.voice.WhisperModel", return_value=_mock_model("hi")) as ctor:
        transcribe_audio(b"one")
        transcribe_audio(b"two")
    assert ctor.call_count == 1


def test_transcribe_uses_configured_model_size(monkeypatch):
    _reset_singleton()
    monkeypatch.setenv("WHISPER_MODEL_SIZE", "medium")
    import importlib
    importlib.reload(voice)
    with patch("chatbot.voice.WhisperModel", return_value=_mock_model("hi")) as ctor:
        voice.transcribe_audio(b"audio")
    assert ctor.call_args.args[0] == "medium"
    monkeypatch.delenv("WHISPER_MODEL_SIZE", raising=False)
    importlib.reload(voice)
