import os
os.environ.setdefault("GEMINI_API_KEY", "test-key-not-real")

from unittest.mock import MagicMock, patch
import pytest
from chatbot.lab_reader import read_lab_image


def _mock_client(text):
    client = MagicMock()
    client.models.generate_content.return_value = MagicMock(text=text)
    return client


def test_read_lab_image_returns_stripped_text():
    with patch("chatbot.lab_reader.genai.Client", return_value=_mock_client("  ملخص التحليل  ")):
        result = read_lab_image(b"fake-image-bytes", "image/jpeg")
    assert result == "ملخص التحليل"


def test_read_lab_image_uses_temperature_zero():
    client = _mock_client("ملخص")
    with patch("chatbot.lab_reader.genai.Client", return_value=client):
        read_lab_image(b"fake-image-bytes", "image/png")
    kwargs = client.models.generate_content.call_args.kwargs
    assert kwargs["config"].temperature == 0


def test_read_lab_image_passes_through_mime_type():
    client = _mock_client("ملخص")
    with patch("chatbot.lab_reader.genai.Client", return_value=client):
        read_lab_image(b"fake-image-bytes", "image/png")
    kwargs = client.models.generate_content.call_args.kwargs
    assert kwargs["contents"][1].inline_data.mime_type == "image/png"


def test_read_lab_image_raises_on_gemini_failure():
    client = MagicMock()
    client.models.generate_content.side_effect = Exception("boom")
    with patch("chatbot.lab_reader.genai.Client", return_value=client):
        with pytest.raises(Exception, match="boom"):
            read_lab_image(b"fake-image-bytes", "image/jpeg")


def test_read_lab_image_raises_without_api_key():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            read_lab_image(b"fake-image-bytes", "image/jpeg")
