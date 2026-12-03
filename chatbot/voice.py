import io
import os
import threading

from faster_whisper import WhisperModel

from chatbot.logging_config import get_logger

logger = get_logger("voice")

# Runs fully on-device (CTranslate2, CPU) - no network call, no data leaving
# the machine, unlike the Gemini-based Tier 3 fallback. int8 keeps CPU
# inference fast; override the model size via env var if accuracy needs
# outweigh speed (e.g. WHISPER_MODEL_SIZE=medium).
_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")

# Biases decoding toward this hospital's actual vocabulary (doctor/specialty
# terms, booking/cancel/refill phrasing) the same way the old Gemini prompt did.
_INITIAL_PROMPT = (
    "مستشفى الرعاية. حجز موعد، إلغاء موعد، تجديد وصفة طبية، الأقسام والأطباء."
)

_model = None
_model_lock = threading.Lock()


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                logger.info("whisper_model_loading", extra={"model_size": _MODEL_SIZE})
                _model = WhisperModel(_MODEL_SIZE, device="cpu", compute_type="int8")
    return _model


def transcribe_audio(audio_bytes: bytes, mime_type: str = "") -> str:
    """
    mime_type is accepted for call-site compatibility but unused: faster-whisper
    decodes via ffmpeg and detects the container itself, unlike the old
    Gemini path which needed the exact MIME type it was documented to accept.
    """
    model = _get_model()
    segments, _info = model.transcribe(
        io.BytesIO(audio_bytes),
        initial_prompt=_INITIAL_PROMPT,
        vad_filter=True,
    )
    return "".join(segment.text for segment in segments).strip()
