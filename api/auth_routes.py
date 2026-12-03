"""Patient authentication and self-service account routes (/auth/*).

See CLAUDE.md's "Patient Authentication" section for the full rationale —
additive to the existing anonymous chat flows, not a hard auth gate.
"""
import re

from flask import Blueprint, request, g, jsonify

from chatbot.db import get_db, normalize_phone, is_valid_saudi_mobile
from chatbot.auth import hash_password, verify_password, issue_token
from chatbot.crypto import decrypt

from api.helpers import require_auth, _rate_limited, _claim_anonymous_session, _ensure_feedback_table

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/auth/register", methods=["POST"])
def auth_register():
    """
    {phone, password, name} -> {token, patient_id}
    - New phone: creates a patient row.
    - Existing phone with no password yet: "claims" that seeded demo record.
    - Existing phone that already has a password: rejected (409).
    """
    if _rate_limited(f"authreg:{request.remote_addr}", limit=10):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429

    data = request.get_json(silent=True) or {}
    phone    = normalize_phone((data.get("phone") or "").strip())
    password = data.get("password") or ""
    name     = (data.get("name") or "").strip()

    if not is_valid_saudi_mobile(phone):
        return jsonify({"error": "رقم الجوال غير صحيح"}), 400
    if len(password) < 8:
        return jsonify({"error": "كلمة المرور يجب ألا تقل عن 8 أحرف"}), 400
    # Found live (2026-10-16, 6-agent QA sweep, agent 3): length-only policy
    # accepted e.g. "aaaaaaaa"/"12345678". A minimal letter+digit requirement
    # — not a full strength meter — closes the most trivially weak cases.
    if not (re.search(r'[A-Za-z]', password) and re.search(r'\d', password)):
        return jsonify({"error": "كلمة المرور يجب أن تحتوي على حرف ورقم على الأقل"}), 400

    db = get_db()
    row = db.execute("SELECT Patient_ID, Password_Hash FROM patient WHERE Phone = ?", (phone,)).fetchone()

    if row and row["Password_Hash"]:
        return jsonify({"error": "الحساب مسجل مسبقاً"}), 409

    pw_hash = hash_password(password)
    if row:
        patient_id = row["Patient_ID"]
        db.execute("UPDATE patient SET Password_Hash = ? WHERE Patient_ID = ?", (pw_hash, patient_id))
    else:
        if not name:
            return jsonify({"error": "الاسم مطلوب"}), 400
        cur = db.execute(
            "INSERT INTO patient (Patient_Name, Phone, Password_Hash) VALUES (?, ?, ?)",
            (name, phone, pw_hash),
        )
        patient_id = cur.lastrowid
    db.commit()

    _claim_anonymous_session(db, patient_id, (data.get("session_id") or "").strip())

    patient_name = db.execute(
        "SELECT Patient_Name FROM patient WHERE Patient_ID = ?", (patient_id,)
    ).fetchone()["Patient_Name"]
    return jsonify({"token": issue_token(patient_id), "patient_id": patient_id, "name": patient_name})


@auth_bp.route("/auth/login", methods=["POST"])
def auth_login():
    if _rate_limited(f"authlogin:{request.remote_addr}", limit=10):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429

    data = request.get_json(silent=True) or {}
    phone    = normalize_phone((data.get("phone") or "").strip())
    password = data.get("password") or ""

    row = get_db().execute(
        "SELECT Patient_ID, Patient_Name, Password_Hash FROM patient WHERE Phone = ?", (phone,)
    ).fetchone()

    if not row or not row["Password_Hash"] or not verify_password(password, row["Password_Hash"]):
        return jsonify({"error": "رقم الجوال أو كلمة المرور غير صحيحة"}), 401

    _claim_anonymous_session(get_db(), row["Patient_ID"], (data.get("session_id") or "").strip())

    return jsonify({
        "token": issue_token(row["Patient_ID"]),
        "patient_id": row["Patient_ID"],
        "name": row["Patient_Name"],
    })


@auth_bp.route("/auth/me/bookings", methods=["GET"])
@require_auth
def auth_my_bookings():
    row = get_db().execute("SELECT Phone FROM patient WHERE Patient_ID = ?", (g.patient_id,)).fetchone()
    if not row or not row["Phone"]:
        return jsonify({"bookings": [], "count": 0})

    rows = get_db().execute(
        "SELECT id, booking_code, doctor_name, specialty, preferred_day, preferred_date, status, created_at "
        "FROM chatbot_booking WHERE patient_phone = ? ORDER BY created_at DESC",
        (row["Phone"],),
    ).fetchall()
    bookings = [dict(r) for r in rows]
    return jsonify({"bookings": bookings, "count": len(bookings)})


_TIMELINE_TICKET_TYPE = {
    'medication_refill': 'refill',
    'complaint': 'complaint',
    'second_opinion': 'second_opinion',
    'human_escalation': 'escalation',
}


@auth_bp.route("/auth/me/timeline", methods=["GET"])
@require_auth
def auth_my_timeline():
    """PLAN_PHASE4_FINAL.md's patient journey timeline (2026-09-22) —
    aggregates every event type this patient has across the app into one
    sorted list. Bookings are matched by phone (same as /auth/me/bookings —
    picks up bookings made anonymously with this phone before the account
    existed too); triage/tickets are matched by patient_id, which is only
    ever set for sessions that were authenticated at the time, so there's no
    equivalent anonymous-phone fallback for those two."""
    db = get_db()
    events = []

    phone_row = db.execute("SELECT Phone FROM patient WHERE Patient_ID = ?", (g.patient_id,)).fetchone()
    phone = phone_row["Phone"] if phone_row else None
    if phone:
        for r in db.execute(
            "SELECT booking_code, doctor_name, specialty, preferred_day, preferred_date, status, created_at "
            "FROM chatbot_booking WHERE patient_phone = ?", (phone,)
        ).fetchall():
            events.append({
                "type": "booking",
                "created_at": r["created_at"],
                "title": f"حجز موعد — {r['doctor_name']}",
                "detail": f"{r['specialty']} · {r['preferred_day']} ({r['preferred_date']}) · {r['status']}",
            })

    for r in db.execute(
        "SELECT intent, message, status, created_at FROM tickets WHERE patient_id = ?", (g.patient_id,)
    ).fetchall():
        events.append({
            "type": _TIMELINE_TICKET_TYPE.get(r["intent"], "ticket"),
            "created_at": r["created_at"],
            "title": {
                "medication_refill": "طلب تجديد وصفة",
                "complaint": "شكوى",
                "second_opinion": "طلب رأي طبي ثانٍ",
                "human_escalation": "تحويل لموظف",
            }.get(r["intent"], "طلب دعم"),
            "detail": f"{r['message'][:80]} · {r['status']}",
        })

    for r in db.execute(
        "SELECT body_area, symptom, triage_level, red_flag_triggered, recommended_specialty, created_at "
        "FROM triage_log WHERE patient_id = ?", (g.patient_id,)
    ).fetchall():
        body_area = decrypt(r["body_area"])
        symptom = decrypt(r["symptom"])
        if r["red_flag_triggered"]:
            detail = f"{body_area} — {symptom} · تحويل فوري للطوارئ"
        else:
            detail = f"{body_area} — {symptom} · [{r['triage_level']}] {r['recommended_specialty']}"
        events.append({
            "type": "triage",
            "created_at": r["created_at"],
            "title": "فحص أعراض",
            "detail": detail,
        })

    events.sort(key=lambda e: e["created_at"] or "", reverse=True)
    return jsonify({"events": events, "count": len(events)})


@auth_bp.route("/auth/me/notifications", methods=["GET"])
@require_auth
def auth_my_notifications():
    """PLAN_PHASE4_FINAL.md's proactive follow-up engine (2026-09-22) —
    undismissed notifications created by the APScheduler job in
    chatbot/followup.py, checked whenever the patient opens the chat.
    In-app only, never pushed."""
    rows = get_db().execute(
        "SELECT id, type, message, related_type, related_id, created_at FROM notifications "
        "WHERE patient_id = ? AND dismissed = 0 ORDER BY created_at DESC",
        (g.patient_id,),
    ).fetchall()
    notifications = [dict(r) for r in rows]
    return jsonify({"notifications": notifications, "count": len(notifications)})


@auth_bp.route("/auth/me/notifications/<int:notification_id>/dismiss", methods=["POST"])
@require_auth
def auth_dismiss_notification(notification_id):
    cur = get_db().execute(
        "UPDATE notifications SET dismissed = 1 WHERE id = ? AND patient_id = ?",
        (notification_id, g.patient_id),
    )
    get_db().commit()
    if cur.rowcount == 0:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"ok": True})


@auth_bp.route("/auth/me/history", methods=["GET"])
@require_auth
def auth_my_history():
    """One row per past session_id logged while authenticated (see
    _optional_patient_id — anonymous turns before login aren't linked and
    won't show up here), newest activity first."""
    _ensure_feedback_table()
    rows = get_db().execute(
        "SELECT session_id, MIN(created_at) AS started_at, MAX(created_at) AS last_message_at, "
        "COUNT(*) AS turn_count, "
        "(SELECT user_message FROM chat_feedback f2 WHERE f2.session_id = f1.session_id "
        " AND f2.patient_id = f1.patient_id ORDER BY f2.created_at ASC LIMIT 1) AS preview "
        "FROM chat_feedback f1 WHERE patient_id = ? "
        "GROUP BY session_id ORDER BY last_message_at DESC",
        (g.patient_id,),
    ).fetchall()
    conversations = [dict(r) for r in rows]
    for conv in conversations:
        conv["preview"] = decrypt(conv["preview"])
    return jsonify({"conversations": conversations, "count": len(conversations)})


@auth_bp.route("/auth/me/history/<session_id>", methods=["GET"])
@require_auth
def auth_my_history_detail(session_id):
    _ensure_feedback_table()
    rows = get_db().execute(
        "SELECT user_message, bot_reply, tier, intent, confidence, created_at "
        "FROM chat_feedback WHERE session_id = ? AND patient_id = ? ORDER BY created_at ASC",
        (session_id, g.patient_id),
    ).fetchall()
    if not rows:
        return jsonify({"error": "Not found"}), 404
    turns = [dict(r) for r in rows]
    for turn in turns:
        turn["user_message"] = decrypt(turn["user_message"])
        turn["bot_reply"] = decrypt(turn["bot_reply"])
    return jsonify({"session_id": session_id, "turns": turns})


@auth_bp.route("/auth/me/delete", methods=["DELETE"])
@require_auth
def auth_me_delete():
    """
    Data-subject deletion request (PDPL right to erasure), scoped to what the
    chatbot app itself collected — chat logs, chat-originated bookings and
    escalation tickets, and login credentials. Deliberately does NOT touch
    the underlying `patient` demographic row or the hospital's own clinical
    records (diagnosis, prescription, medical_history, ...): those are the
    hospital's legally-retained medical record, not "chatbot data", and a
    right-to-erasure request doesn't override a separate legal retention
    obligation the controller has for the same person's health records.
    """
    db = get_db()
    row = db.execute("SELECT Phone FROM patient WHERE Patient_ID = ?", (g.patient_id,)).fetchone()
    phone = row["Phone"] if row else None

    _ensure_feedback_table()
    deleted = {
        "chat_feedback": db.execute(
            "DELETE FROM chat_feedback WHERE patient_id = ?", (g.patient_id,)
        ).rowcount,
        # Found live (2026-10-22 security audit, finding L3): this endpoint
        # claims full chatbot-data erasure but never deleted triage_log or
        # notifications rows, both of which key on patient_id directly (see
        # chatbot/db.py's schemas) the same way chat_feedback does above.
        "triage_log": db.execute(
            "DELETE FROM triage_log WHERE patient_id = ?", (g.patient_id,)
        ).rowcount,
        "notifications": db.execute(
            "DELETE FROM notifications WHERE patient_id = ?", (g.patient_id,)
        ).rowcount,
        "chatbot_booking": 0,
        "tickets": 0,
    }
    if phone:
        deleted["chatbot_booking"] = db.execute(
            "DELETE FROM chatbot_booking WHERE patient_phone = ?", (phone,)
        ).rowcount
        deleted["tickets"] = db.execute(
            "DELETE FROM tickets WHERE patient_phone = ?", (phone,)
        ).rowcount

    db.execute("UPDATE patient SET Password_Hash = NULL WHERE Patient_ID = ?", (g.patient_id,))
    db.commit()

    return jsonify({"ok": True, "deleted": deleted})
