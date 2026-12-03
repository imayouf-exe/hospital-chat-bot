"""Public, no-login directory endpoints — booking lookup, the doctor
directory, and the FAQ directory. Same trust level as each other.
"""
from flask import Blueprint, request, jsonify

from chatbot.db import get_db, normalize_phone

from api.helpers import _rate_limited

directory_bp = Blueprint("directory", __name__)


@directory_bp.route("/booking/lookup", methods=["POST"])
def booking_lookup():
    """
    Public endpoint — no login required.
    Accepts: {phone: "05..."} or {booking_code: "04213"} or both.
    - booking_code + matching phone -> full details
    - phone alone, or booking_code alone -> status only (no doctor/specialty/
      date on either — a phone number alone isn't a real second factor, so
      full details require both. See PLAN_2026-09-22.md item 6 for the
      longer-term fix — gating this behind real account auth.)
    """
    if _rate_limited(f"lookup:{request.remote_addr}"):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429

    data = request.get_json(silent=True) or {}
    raw_phone    = normalize_phone((data.get("phone") or "").strip())
    booking_code = (data.get("booking_code") or "").strip()

    if booking_code and raw_phone:
        rows = get_db().execute(
            "SELECT booking_code, doctor_name, specialty, preferred_day, preferred_date, status, created_at "
            "FROM chatbot_booking WHERE booking_code = ? AND patient_phone = ?",
            (booking_code, raw_phone),
        ).fetchall()
    elif booking_code:
        rows = get_db().execute(
            "SELECT booking_code, status FROM chatbot_booking WHERE booking_code = ?",
            (booking_code,),
        ).fetchall()
    elif len(raw_phone) >= 9:
        rows = get_db().execute(
            "SELECT booking_code, status FROM chatbot_booking "
            "WHERE patient_phone = ? ORDER BY created_at DESC LIMIT 10",
            (raw_phone,),
        ).fetchall()
    else:
        return jsonify({"error": "أدخل رقم الجوال أو رقم الحجز"}), 400

    bookings = [dict(r) for r in rows]
    return jsonify({"bookings": bookings, "count": len(bookings)})


@directory_bp.route("/doctors", methods=["GET"])
def doctors_directory():
    """Public, no login — same trust level as /booking/lookup. Only the
    fields already shown in chat responses (mirrors chatbot/fallback.py's
    _build_context() column selection); Email/Contact/License_No are
    internal-facing and deliberately excluded from a public directory."""
    if _rate_limited(f"doctors:{request.remote_addr}"):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429
    rows = get_db().execute(
        "SELECT Doctor_ID, Doctor_Name, Doctor_Name_EN, Specialization, "
        "Available_Days, Available_Hours, Building, Floor FROM doctor "
        "WHERE Is_Active = 1 ORDER BY Specialization, Doctor_Name"
    ).fetchall()
    return jsonify({"doctors": [dict(r) for r in rows]})


@directory_bp.route("/faq", methods=["GET"])
def faq_directory():
    """Public, no login — same trust level as /booking/lookup."""
    if _rate_limited(f"faq:{request.remote_addr}"):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429
    rows = get_db().execute(
        "SELECT id, question, answer, keywords, category FROM faq ORDER BY category, id"
    ).fetchall()
    return jsonify({"faq": [dict(r) for r in rows]})
