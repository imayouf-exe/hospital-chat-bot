"""Patient-facing chat endpoints: the landing page, health check, the three
/chat* tiers-pipeline entrypoints, and the auto-log/vote feedback endpoint.
"""
import os
import time
import uuid

from flask import Blueprint, request, jsonify, current_app

from chatbot.pipeline import chat
from chatbot.voice import transcribe_audio
from chatbot.lab_reader import read_lab_image
from chatbot import consent_flow, session_store
from chatbot.crypto import encrypt
from chatbot.db import get_db
from chatbot.logging_config import get_logger

from api.helpers import _rate_limited, _optional_patient_id, _ensure_feedback_table, _validate_feedback_meta

logger = get_logger("api")

chat_bp = Blueprint("chat", __name__)


@chat_bp.route("/", methods=["GET"])
def index():
    return current_app.send_static_file("index.html")


@chat_bp.route("/health", methods=["GET"])
def health():
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
    return jsonify({"status": "ok", "gemini": bool(api_key)})


@chat_bp.route("/chat", methods=["POST"])
def chat_endpoint():
    data = request.get_json(silent=True)
    if not data or "message" not in data:
        return jsonify({"error": "Missing 'message' field"}), 400

    message = data["message"].strip()
    if not message:
        return jsonify({"error": "Message cannot be empty"}), 400

    session_id = data.get("session_id") or None
    request_id = uuid.uuid4().hex[:12]

    # Rate limit per IP (always enforced) and per session (extra layer when present)
    if _rate_limited(f"chat:{request.remote_addr}"):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429
    if session_id and _rate_limited(session_id):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429

    started = time.perf_counter()
    result = chat(message, session_id=session_id, patient_id=_optional_patient_id())
    latency_ms = round((time.perf_counter() - started) * 1000, 1)

    logger.info("chat_request", extra={
        "request_id": request_id,
        "session_id": session_id,
        "tier": result.get("tier"),
        "intent": result.get("intent"),
        "confidence": result.get("confidence"),
        "latency_ms": latency_ms,
    })

    return jsonify(result)


@chat_bp.route("/chat/voice", methods=["POST"])
def chat_voice_endpoint():
    """
    multipart/form-data: {audio: <file>, session_id: <str>} -> transcribe
    locally via faster-whisper, then run the exact same chat() pipeline as
    /chat. Response shape is /chat's, plus a top-level "transcript" field.
    """
    if "audio" not in request.files:
        return jsonify({"error": "Missing 'audio' file"}), 400

    audio_file = request.files["audio"]
    audio_bytes = audio_file.read()
    if not audio_bytes:
        return jsonify({"error": "لم يتم تسجيل أي صوت."}), 400
    if len(audio_bytes) > 10 * 1024 * 1024:
        return jsonify({"error": "الملف الصوتي كبير جداً."}), 400

    session_id = request.form.get("session_id") or None
    request_id = uuid.uuid4().hex[:12]

    if _rate_limited(f"chat:{request.remote_addr}"):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429
    if session_id and _rate_limited(session_id):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429

    started = time.perf_counter()
    try:
        transcript = transcribe_audio(audio_bytes)
    except Exception as e:
        logger.error("voice_transcription_error", extra={"error": str(e)})
        return jsonify({"error": "تعذر فهم التسجيل الصوتي. حاول مرة أخرى."}), 502

    if not transcript:
        return jsonify({"error": "لم أتمكن من سماع أي كلام واضح. حاول مرة أخرى."}), 400

    result = chat(transcript, session_id=session_id, patient_id=_optional_patient_id())
    latency_ms = round((time.perf_counter() - started) * 1000, 1)

    logger.info("chat_voice_request", extra={
        "request_id": request_id,
        "session_id": session_id,
        "tier": result.get("tier"),
        "intent": result.get("intent"),
        "confidence": result.get("confidence"),
        "latency_ms": latency_ms,
    })

    result["transcript"] = transcript
    return jsonify(result)


_ALLOWED_LAB_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}


@chat_bp.route("/chat/lab-image", methods=["POST"])
def chat_lab_image_endpoint():
    """
    multipart/form-data: {image: <file>, session_id: <str>} -> Gemini vision
    extracts printed lab values and flags anything outside the printed
    reference range, in plain Arabic, always closing with a "not a
    diagnosis" disclaimer (chatbot/lab_reader.py). Unlike /chat and
    /chat/voice, this does NOT go through the tier-routed chat() pipeline
    (there's no intent to classify for an image) — it requires consent to
    already have been given via a normal text/voice turn first, rather than
    reimplementing the consent-prompt-and-replay dance for an image upload.
    """
    if "image" not in request.files:
        return jsonify({"error": "Missing 'image' file"}), 400

    image_file = request.files["image"]
    image_bytes = image_file.read()
    if not image_bytes:
        return jsonify({"error": "لم يتم رفع أي صورة."}), 400
    if len(image_bytes) > 10 * 1024 * 1024:
        return jsonify({"error": "حجم الصورة كبير جداً."}), 400
    # Found live (2026-10-16, 6-agent QA sweep, agent 3): image_file.mimetype
    # is purely client-supplied (the browser's reported Content-Type), never
    # checked here before being sent straight to the Gemini vision call below
    # — no server-side defense-in-depth against an arbitrary file upload.
    if (image_file.mimetype or "") not in _ALLOWED_LAB_IMAGE_MIMES:
        return jsonify({"error": "صيغة الملف غير مدعومة. يرجى رفع صورة JPEG أو PNG أو WEBP أو HEIC."}), 400

    session_id = request.form.get("session_id") or None
    if not session_id or not consent_flow.has_given_consent(session_id):
        return jsonify({"error": "يرجى بدء محادثة والموافقة على معالجة البيانات أولاً."}), 400
    request_id = uuid.uuid4().hex[:12]

    if _rate_limited(f"chat:{request.remote_addr}"):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429
    if _rate_limited(session_id):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429

    mime_type = image_file.mimetype or "image/jpeg"
    started = time.perf_counter()
    try:
        analysis = read_lab_image(image_bytes, mime_type)
    except Exception as e:
        logger.error("lab_image_error", extra={"error": str(e)})
        return jsonify({"error": "تعذر تحليل الصورة. حاول مرة أخرى."}), 502

    if not analysis:
        return jsonify({"error": "تعذر استخراج أي محتوى من الصورة. حاول مرة أخرى."}), 400

    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    # No raw image bytes or extracted text logged — same privacy posture as
    # /chat/voice not logging raw transcript text.
    logger.info("chat_lab_image_request", extra={
        "request_id": request_id,
        "session_id": session_id,
        "latency_ms": latency_ms,
    })

    session_store.add_turn(session_id, 'user', '[صورة تقرير مخبري]', 'lab_image')
    session_store.add_turn(session_id, 'bot', analysis)

    return jsonify({"response": analysis})


@chat_bp.route("/feedback", methods=["POST"])
def feedback_endpoint():
    """
    Two modes:
      - Auto-log: frontend posts {session_id, user_message, bot_reply, meta} → returns {feedback_id}
      - User vote: frontend posts {feedback_id, feedback: "up"/"down", note?} → updates row
    """
    # Found live (2026-10-22 security audit, finding M3): every sibling
    # /chat* route rate-limits by IP; this one never did.
    if _rate_limited(f"feedback:{request.remote_addr}"):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429

    _ensure_feedback_table()
    data = request.get_json(silent=True) or {}
    feedback_id = data.get("feedback_id")

    # Update vote on existing log — scoped to the session that created it, so
    # feedback_id (a guessable autoincrement int) can't be used to tamper with
    # another session's row.
    if feedback_id:
        vote = (data.get("feedback") or "").strip().lower()
        note = (data.get("note") or "").strip()
        session_id = (data.get("session_id") or "").strip()
        if vote not in ("up", "down", ""):
            return jsonify({"error": "feedback must be 'up' or 'down'"}), 400
        if not session_id:
            return jsonify({"error": "session_id is required"}), 400
        cur = get_db().execute(
            "UPDATE chat_feedback SET feedback=?, note=? WHERE id=? AND session_id=?",
            (vote or None, note or None, feedback_id, session_id),
        )
        get_db().commit()
        if cur.rowcount == 0:
            return jsonify({"error": "Not found"}), 404
        return jsonify({"ok": True})

    # Create new log entry
    user_message = (data.get("user_message") or "").strip()
    bot_reply    = (data.get("bot_reply") or "").strip()
    if not user_message or not bot_reply:
        return jsonify({"error": "user_message and bot_reply are required"}), 400

    # Found live (2026-10-22 security audit, finding H1): meta.tier/intent/
    # confidence came from a fully unauthenticated caller with zero
    # validation -- the attacker-controlled meta.intent value is what made
    # the staff-dashboard stored-XSS chain (finding C1) possible in the
    # first place.
    meta = _validate_feedback_meta(data.get("meta") or {})
    session_id = data.get("session_id")
    tier       = meta["tier"]
    intent     = meta["intent"]
    confidence = meta["confidence"]
    raw_meta   = data.get("meta") or {}
    sources    = ", ".join(raw_meta.get("sources") or []) if isinstance(raw_meta.get("sources"), list) else (raw_meta.get("sources") or "")
    patient_id = _optional_patient_id()

    cur = get_db().execute(
        "INSERT INTO chat_feedback (session_id, user_message, bot_reply, tier, intent, confidence, sources, patient_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, encrypt(user_message), encrypt(bot_reply), tier, intent, confidence, sources, patient_id),
    )
    get_db().commit()
    return jsonify({"ok": True, "feedback_id": cur.lastrowid})
