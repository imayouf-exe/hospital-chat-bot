"""Staff-only routes (/staff/*) — login, audit log, conversation review,
analytics, tickets, red-team scanning, and doctor/FAQ admin CRUD.
"""
import json
import re

from flask import Blueprint, request, g, jsonify

from chatbot.db import get_db
from chatbot.tickets import get_all_tickets, update_ticket
from chatbot.auth import verify_password, issue_staff_token
from chatbot.redteam import run_red_team
from chatbot.explain import explain_classification
from chatbot.analytics_copilot import ask_analytics, UnmatchedQuestion
from chatbot.no_show_model import list_upcoming_with_risk
from chatbot.crypto import decrypt
from chatbot.escalation_summary import summarize_escalation
from chatbot.logging_config import get_logger

from api.helpers import require_staff_auth, _audit, _rate_limited, _ensure_feedback_table, _csv_sanitize

logger = get_logger("api")

staff_bp = Blueprint("staff", __name__)


@staff_bp.route("/staff/login", methods=["POST"])
def staff_login():
    if _rate_limited(f"stafflogin:{request.remote_addr}", limit=10):
        return jsonify({"error": "طلبات كثيرة — انتظر دقيقة ثم أعد المحاولة."}), 429

    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    row = get_db().execute(
        "SELECT Employee_ID, Name, Password_Hash FROM employee WHERE Username = ?", (username,)
    ).fetchone()

    if not row or not row["Password_Hash"] or not verify_password(password, row["Password_Hash"]):
        return jsonify({"error": "اسم المستخدم أو كلمة المرور غير صحيحة"}), 401

    return jsonify({
        "token": issue_staff_token(row["Employee_ID"], username),
        "employee_id": row["Employee_ID"],
        "name": row["Name"],
    })


@staff_bp.route("/staff/audit-log", methods=["GET"])
@require_staff_auth
def staff_audit_log():
    rows = get_db().execute(
        "SELECT id, employee_id, username, action, resource_id, created_at "
        "FROM staff_audit_log ORDER BY id DESC LIMIT 200"
    ).fetchall()
    return jsonify({"entries": [dict(r) for r in rows]})


@staff_bp.route("/staff/triage-log", methods=["GET"])
@require_staff_auth
def staff_triage_log():
    """Staff-visible symptom-triage sessions (PLAN_PHASE3_SCOPING.md's 'log
    it' decision, 2026-09-22). body_area/symptom are decrypted on read, same
    pattern as /auth/me/history's chat_feedback fields."""
    _audit("view_triage_log")
    rows = get_db().execute(
        "SELECT id, session_id, patient_id, body_area, symptom, severity, duration, "
        "red_flag_triggered, triage_level, recommended_specialty, created_at "
        "FROM triage_log ORDER BY id DESC LIMIT 200"
    ).fetchall()
    entries = []
    for r in rows:
        entry = dict(r)
        entry["body_area"] = decrypt(entry["body_area"])
        entry["symptom"] = decrypt(entry["symptom"])
        entries.append(entry)
    return jsonify({"entries": entries})


@staff_bp.route("/staff/conversations", methods=["GET"])
@require_staff_auth
def staff_conversations():
    """Conversation-replay/annotation tool (PLAN_PHASE4_FINAL.md, 2026-09-22)
    — staff-wide session list (unlike /auth/me/history, not scoped to one
    patient), newest activity first. Reads chat_feedback, the same table
    /staff/analytics already aggregates — no new instrumentation."""
    _ensure_feedback_table()
    _audit("view_conversations")
    rows = get_db().execute(
        "SELECT session_id, MIN(created_at) AS started_at, MAX(created_at) AS last_message_at, "
        "COUNT(*) AS turn_count, "
        "(SELECT user_message FROM chat_feedback f2 WHERE f2.session_id = f1.session_id "
        " ORDER BY f2.created_at ASC LIMIT 1) AS preview "
        "FROM chat_feedback f1 GROUP BY session_id ORDER BY last_message_at DESC LIMIT 100"
    ).fetchall()
    conversations = [dict(r) for r in rows]
    for conv in conversations:
        conv["preview"] = decrypt(conv["preview"])
    return jsonify({"conversations": conversations, "count": len(conversations)})


@staff_bp.route("/staff/conversations/<session_id>", methods=["GET"])
@require_staff_auth
def staff_conversation_detail(session_id):
    _ensure_feedback_table()
    _audit("view_conversation", session_id)
    rows = get_db().execute(
        "SELECT id, user_message, bot_reply, tier, intent, confidence, created_at "
        "FROM chat_feedback WHERE session_id = ? ORDER BY created_at ASC",
        (session_id,),
    ).fetchall()
    if not rows:
        return jsonify({"error": "Not found"}), 404
    turns = [dict(r) for r in rows]
    annotated = {
        r["chat_feedback_id"]: r["corrected_intent"]
        for r in get_db().execute(
            "SELECT chat_feedback_id, corrected_intent FROM annotations WHERE session_id = ?", (session_id,)
        ).fetchall()
    }
    for turn in turns:
        turn["user_message"] = decrypt(turn["user_message"])
        turn["bot_reply"] = decrypt(turn["bot_reply"])
        turn["corrected_intent"] = annotated.get(turn["id"])
    return jsonify({"session_id": session_id, "turns": turns})


@staff_bp.route("/staff/annotations", methods=["POST"])
@require_staff_auth
def staff_create_annotation():
    """Records a staff correction of a misclassified turn — the raw material
    for the next AraBERT retraining round (GET /staff/annotations/export).
    Safety gate: downgrading a turn that was originally classified
    `emergency` away from `emergency` requires an explicit confirm_downgrade
    flag, so a single staff click can't silently produce a training row that
    would teach the model to stop catching a real emergency phrase — the
    kind of regression this project's own retrain history (v1.13) has
    treated as independently blocking regardless of anything else."""
    data = request.get_json(silent=True) or {}
    chat_feedback_id = data.get("chat_feedback_id")
    corrected_intent = (data.get("corrected_intent") or "").strip()
    confirm_downgrade = bool(data.get("confirm_downgrade"))

    if not chat_feedback_id or not corrected_intent:
        return jsonify({"error": "chat_feedback_id and corrected_intent are required"}), 400

    row = get_db().execute(
        "SELECT session_id, intent, tier FROM chat_feedback WHERE id = ?", (chat_feedback_id,)
    ).fetchone()
    if not row:
        return jsonify({"error": "Not found"}), 404

    if row["intent"] == "emergency" and corrected_intent != "emergency" and not confirm_downgrade:
        return jsonify({
            "error": "هذا التصنيف الأصلي كان طارئاً — يرجى تأكيد التغيير صراحةً (confirm_downgrade) قبل المتابعة.",
            "requires_confirmation": True,
        }), 400

    get_db().execute(
        "INSERT INTO annotations (chat_feedback_id, session_id, original_intent, original_tier, "
        "corrected_intent, employee_id, username) VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(chat_feedback_id) DO UPDATE SET corrected_intent = excluded.corrected_intent, "
        "employee_id = excluded.employee_id, username = excluded.username, created_at = CURRENT_TIMESTAMP",
        (chat_feedback_id, row["session_id"], row["intent"], row["tier"], corrected_intent, g.employee_id, g.staff_username),
    )
    get_db().commit()
    _audit("create_annotation", chat_feedback_id)
    return jsonify({"ok": True})


@staff_bp.route("/staff/annotations/export", methods=["GET"])
@require_staff_auth
def staff_export_annotations():
    _audit("export_annotations")
    rows = get_db().execute(
        "SELECT a.corrected_intent, f.user_message "
        "FROM annotations a JOIN chat_feedback f ON f.id = a.chat_feedback_id "
        "ORDER BY a.created_at ASC"
    ).fetchall()
    training_rows = [
        {"text": decrypt(r["user_message"]), "intent": r["corrected_intent"]}
        for r in rows if decrypt(r["user_message"])
    ]

    if request.args.get("format") == "csv":
        import csv
        import io
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["text", "intent"])
        for row in training_rows:
            # Found live (2026-10-22 security audit, finding H2): row["text"]
            # is raw decrypted patient message text, fully patient-
            # controlled -- a message starting with =/+/-/@ is interpreted
            # as a formula by Excel/Sheets when this file is later opened
            # there (CWE-1236). row["intent"] is a controlled enum, not
            # patient text, so it's left untouched.
            writer.writerow([_csv_sanitize(row["text"]), row["intent"]])
        from flask import current_app
        return current_app.response_class(buf.getvalue(), mimetype="text/csv", headers={
            "Content-Disposition": "attachment; filename=annotations_export.csv"
        })

    return jsonify({"rows": training_rows, "count": len(training_rows)})


@staff_bp.route("/staff/explain", methods=["POST"])
@require_staff_auth
def staff_explain():
    """Token-attribution tool for the AraBERT classifier (PLAN_PHASE4_FINAL.md,
    2026-09-22) — staff type any phrase, see which words drove the real
    Tier-2 prediction. Runs the real model (chatbot/explain.py), no Gemini
    call involved, so this endpoint is unaffected by the Gemini API quota."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400

    _audit("explain_classification")
    try:
        result = explain_classification(text)
    except Exception as e:
        logger.error("explain_error", extra={"error": str(e)})
        return jsonify({"error": "تعذر تحليل النص."}), 500
    return jsonify(result)


@staff_bp.route("/staff/analytics/ask", methods=["POST"])
@require_staff_auth
def staff_analytics_ask():
    """Arabic natural-language analytics copilot (PLAN_PHASE4_FINAL.md,
    2026-09-22) — Gemini only ever picks one of a fixed, whitelisted query
    template + params (chatbot/analytics_copilot.py); it never generates
    SQL, and every value is re-validated server-side before touching the
    database."""
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400

    _audit("ask_analytics", question[:80])
    try:
        answer = ask_analytics(question)
    except UnmatchedQuestion as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.error("analytics_copilot_error", extra={"error": str(e)})
        return jsonify({"error": "تعذر معالجة السؤال."}), 502
    return jsonify({"answer": answer})


@staff_bp.route("/staff/bookings/no-show-risk", methods=["GET"])
@require_staff_auth
def staff_no_show_risk():
    """No-show risk classifier (PLAN_PHASE4_FINAL.md, 2026-09-22) — see
    chatbot/no_show_model.py's module docstring: the underlying model is
    trained on documented synthetic data (no real outcome history exists
    yet), so this is explicitly a demonstration of the technique, not a
    claim of real predictive accuracy on this hospital's actual patients."""
    _audit("view_no_show_risk")
    return jsonify({"bookings": list_upcoming_with_risk()})


@staff_bp.route("/staff/bookings/<int:booking_id>/outcome", methods=["PATCH"])
@require_staff_auth
def staff_record_booking_outcome(booking_id):
    """Records the real outcome of a past booking — no_show=true/false.
    This is also how real training data eventually accumulates for
    chatbot/no_show_model.py, instead of only ever training on synthetic
    data (not itself implemented here — a future retrain's job once enough
    real-labeled rows exist)."""
    data = request.get_json(silent=True) or {}
    if "no_show" not in data:
        return jsonify({"error": "no_show is required"}), 400
    no_show = 1 if data["no_show"] else 0

    cur = get_db().execute(
        "UPDATE chatbot_booking SET no_show = ? WHERE id = ?", (no_show, booking_id)
    )
    get_db().commit()
    if cur.rowcount == 0:
        return jsonify({"error": "Not found"}), 404
    _audit("record_booking_outcome", booking_id)
    return jsonify({"ok": True})


@staff_bp.route("/staff/red-team/run", methods=["POST"])
@require_staff_auth
def staff_run_red_team():
    """On-demand adversarial scan (PLAN_PHASE4_FINAL.md, 2026-09-22) — feeds
    a fixed, small vector corpus (prompt injection, social engineering,
    obfuscated/Arabizi emergency phrasing) through the real chat() pipeline
    and reports what tier/intent handled each one. Nothing persisted;
    results are computed fresh on every call. Several vectors legitimately
    reach Tier 3 (Gemini), so this costs a handful of real API calls per run."""
    _audit("run_red_team_scan")
    results = run_red_team()
    return jsonify({
        "results": results,
        "flagged_count": sum(1 for r in results if r["flagged"]),
        "total_count": len(results),
    })


@staff_bp.route("/staff/tickets", methods=["GET"])
@require_staff_auth
def staff_tickets():
    status_filter = request.args.get("status") or None
    _audit("view_tickets", status_filter)
    return jsonify({"tickets": get_all_tickets(status_filter)})


@staff_bp.route("/staff/tickets/<int:ticket_id>", methods=["PATCH"])
@require_staff_auth
def staff_update_ticket(ticket_id):
    data = request.get_json(silent=True) or {}
    status     = (data.get("status") or "").strip() or None
    staff_note = data.get("staff_note")
    ok = update_ticket(ticket_id, status=status, staff_note=staff_note)
    _audit("update_ticket", ticket_id)
    return jsonify({"ok": ok})


@staff_bp.route("/staff/tickets/<int:ticket_id>/summarize", methods=["POST"])
@require_staff_auth
def staff_summarize_ticket(ticket_id):
    """Lazily generates (and caches) a structured, Gemini-extracted summary
    of the conversation that led to this ticket (PLAN_PHASE4_FINAL.md,
    2026-09-22) — complaint/symptoms/duration/severity/bot actions/
    unresolved issues, never a diagnosis. Pass {"force": true} to regenerate
    instead of returning the cached one."""
    row = get_db().execute(
        "SELECT session_id, intent, message, ai_summary FROM tickets WHERE id = ?", (ticket_id,)
    ).fetchone()
    if not row:
        return jsonify({"error": "Not found"}), 404

    force = (request.get_json(silent=True) or {}).get("force", False)
    if row["ai_summary"] and not force:
        _audit("view_ticket_summary", ticket_id)
        return jsonify({"summary": json.loads(row["ai_summary"]), "cached": True})

    try:
        summary = summarize_escalation(row["session_id"], row["intent"], row["message"])
    except Exception as e:
        logger.error("escalation_summary_error", extra={"error": str(e), "ticket_id": ticket_id})
        return jsonify({"error": "تعذر توليد الملخص. حاول مرة أخرى."}), 502

    get_db().execute(
        "UPDATE tickets SET ai_summary = ? WHERE id = ?", (json.dumps(summary, ensure_ascii=False), ticket_id)
    )
    get_db().commit()
    _audit("generate_ticket_summary", ticket_id)
    return jsonify({"summary": summary, "cached": False})


@staff_bp.route("/staff/analytics", methods=["GET"])
@require_staff_auth
def staff_analytics():
    """
    Aggregates chat_feedback (auto-logged by ui/app.js after every response —
    tier/intent/confidence per real turn), tickets, and chatbot_booking into
    one JSON payload. No new instrumentation — everything here was already
    being written, just never read back.
    """
    _audit("view_analytics")
    _ensure_feedback_table()
    db = get_db()

    tier_distribution = [
        {"tier": r["tier"], "count": r["count"]}
        for r in db.execute(
            "SELECT tier, COUNT(*) AS count FROM chat_feedback "
            "GROUP BY tier ORDER BY tier"
        ).fetchall()
    ]

    intent_distribution = [
        {"intent": r["intent"], "count": r["count"]}
        for r in db.execute(
            "SELECT intent, COUNT(*) AS count FROM chat_feedback "
            "WHERE intent IS NOT NULL AND intent != '' "
            "GROUP BY intent ORDER BY count DESC LIMIT 10"
        ).fetchall()
    ]

    confidence_by_tier = [
        {"tier": r["tier"], "avg_confidence": round(r["avg_confidence"], 4)}
        for r in db.execute(
            "SELECT tier, AVG(confidence) AS avg_confidence FROM chat_feedback "
            "WHERE confidence IS NOT NULL GROUP BY tier ORDER BY tier"
        ).fetchall()
    ]

    feedback_summary = {"up": 0, "down": 0, "none": 0}
    for r in db.execute("SELECT feedback, COUNT(*) AS count FROM chat_feedback GROUP BY feedback").fetchall():
        key = r["feedback"] if r["feedback"] in ("up", "down") else "none"
        feedback_summary[key] += r["count"]

    daily_volume = [
        {"day": r["day"], "count": r["count"]}
        for r in db.execute(
            "SELECT date(created_at) AS day, COUNT(*) AS count FROM chat_feedback "
            "WHERE created_at >= date('now', '-13 days') GROUP BY day ORDER BY day"
        ).fetchall()
    ]

    hourly_volume = [
        {"hour": r["hour"], "count": r["count"]}
        for r in db.execute(
            "SELECT strftime('%H', created_at) AS hour, COUNT(*) AS count FROM chat_feedback "
            "GROUP BY hour ORDER BY hour"
        ).fetchall()
    ]

    tickets_by_status = {
        r["status"]: r["count"]
        for r in db.execute("SELECT status, COUNT(*) AS count FROM tickets GROUP BY status").fetchall()
    }
    tickets_by_intent = {
        r["intent"]: r["count"]
        for r in db.execute("SELECT intent, COUNT(*) AS count FROM tickets GROUP BY intent").fetchall()
    }
    avg_resolution_row = db.execute(
        "SELECT AVG((julianday(updated_at) - julianday(created_at)) * 24) AS avg_hours "
        "FROM tickets WHERE status = 'مُغلق'"
    ).fetchone()
    tickets_summary = {
        "total": sum(tickets_by_status.values()),
        "by_status": tickets_by_status,
        "by_intent": tickets_by_intent,
        "avg_resolution_hours": round(avg_resolution_row["avg_hours"], 1) if avg_resolution_row["avg_hours"] is not None else None,
    }

    bookings_by_specialty = [
        {"specialty": r["specialty"], "count": r["count"]}
        for r in db.execute(
            "SELECT specialty, COUNT(*) AS count FROM chatbot_booking "
            "WHERE specialty IS NOT NULL GROUP BY specialty ORDER BY count DESC"
        ).fetchall()
    ]
    bookings_by_status = {
        r["status"]: r["count"]
        for r in db.execute("SELECT status, COUNT(*) AS count FROM chatbot_booking GROUP BY status").fetchall()
    }
    bookings_summary = {
        "total": sum(bookings_by_status.values()),
        "by_status": bookings_by_status,
        "by_specialty": bookings_by_specialty,
    }

    return jsonify({
        "tier_distribution": tier_distribution,
        "intent_distribution": intent_distribution,
        "confidence_by_tier": confidence_by_tier,
        "feedback_summary": feedback_summary,
        "daily_volume": daily_volume,
        "hourly_volume": hourly_volume,
        "tickets_summary": tickets_summary,
        "bookings_summary": bookings_summary,
    })


# ── Doctor admin — originally scoped to schedule-only edits ("deliberately
# excludes name/specialty/create/delete"); extended here (PLAN_PHASE3_SCOPING.md)
# to the full CRUD the roadmap always described, now that the pattern's
# proven. Deletion is a soft Is_Active flag, not a real DELETE —
# chatbot_booking.doctor_id references existing bookings, so a hard delete
# would either orphan that history or force a destructive cascade.
_WEEKDAYS = ['الأحد', 'الاثنين', 'الثلاثاء', 'الأربعاء', 'الخميس', 'الجمعة', 'السبت']
_HOURS_RANGE_RE = re.compile(r'^(?:[1-9]|1[0-2]):00 (?:ص|م) — (?:[1-9]|1[0-2]):00 (?:ص|م)$')


def _valid_available_days(value: str) -> bool:
    """Constrained to the same grammar day_in_range() (chatbot/db.py) and
    the booking flow's day parsing already understand — never accept free
    text here, or a typo silently mis-parses instead of erroring (a doctor
    can quietly vanish from a day's listings rather than raise a 400).
    day_in_range() itself accepts three shapes: the all-days sentinel, a
    dash range ("X — Y"), or a plain comma-separated list — this must
    accept all three too, or it can't even round-trip a doctor's own
    existing value (caught live: seeded data already uses the dash-range
    shape for one doctor)."""
    if value == 'جميع الأيام':
        return True
    for dash in ('—', '–', '-'):
        if dash in value:
            parts = [p.strip() for p in value.split(dash, 1)]
            return len(parts) == 2 and parts[0] in _WEEKDAYS and parts[1] in _WEEKDAYS
    days = [d.strip() for d in value.split('،')]
    return bool(days) and len(days) == len(set(days)) and all(d in _WEEKDAYS for d in days)


def _valid_available_hours(value: str) -> bool:
    return value == '24 ساعة' or bool(_HOURS_RANGE_RE.match(value))


_DOCTOR_FIELDS = (
    "Doctor_ID, Doctor_Name, Doctor_Name_EN, Specialization, Available_Days, "
    "Available_Hours, Building, Floor, Is_Active"
)


@staff_bp.route("/staff/doctors", methods=["GET"])
@require_staff_auth
def staff_doctors():
    _audit("view_doctors")
    rows = get_db().execute(
        f"SELECT {_DOCTOR_FIELDS} FROM doctor ORDER BY Is_Active DESC, Specialization, Doctor_Name"
    ).fetchall()
    return jsonify({"doctors": [dict(r) for r in rows]})


@staff_bp.route("/staff/doctors", methods=["POST"])
@require_staff_auth
def staff_create_doctor():
    data = request.get_json(silent=True) or {}
    name          = (data.get("name") or "").strip()
    specialty     = (data.get("specialty") or "").strip()
    available_days  = data.get("available_days")
    available_hours = data.get("available_hours")
    name_en       = (data.get("name_en") or "").strip() or None
    building      = (data.get("building") or "").strip() or None
    floor         = (data.get("floor") or "").strip() or None

    if not name:
        return jsonify({"error": "name مطلوب"}), 400
    if not specialty:
        return jsonify({"error": "specialty مطلوب"}), 400
    if not available_days or not _valid_available_days(available_days):
        return jsonify({"error": "قيمة available_days غير صحيحة"}), 400
    if not available_hours or not _valid_available_hours(available_hours):
        return jsonify({"error": "قيمة available_hours غير صحيحة"}), 400

    db = get_db()
    cur = db.execute(
        "INSERT INTO doctor (Doctor_Name, Doctor_Name_EN, Specialization, Available_Days, "
        "Available_Hours, Building, Floor, Is_Active) VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
        (name, name_en, specialty, available_days, available_hours, building, floor),
    )
    db.commit()
    doctor_id = cur.lastrowid
    _audit("create_doctor", doctor_id)

    created = db.execute(f"SELECT {_DOCTOR_FIELDS} FROM doctor WHERE Doctor_ID = ?", (doctor_id,)).fetchone()
    return jsonify({"doctor": dict(created)}), 201


@staff_bp.route("/staff/doctors/<int:doctor_id>", methods=["PATCH"])
@require_staff_auth
def staff_update_doctor(doctor_id):
    data = request.get_json(silent=True) or {}
    available_days  = data.get("available_days")
    available_hours = data.get("available_hours")
    name            = data.get("name")
    name_en         = data.get("name_en")
    specialty       = data.get("specialty")
    building        = data.get("building")
    floor           = data.get("floor")
    is_active       = data.get("is_active")

    if all(v is None for v in (available_days, available_hours, name, name_en, specialty, building, floor, is_active)):
        return jsonify({"error": "لا يوجد حقل لتحديثه"}), 400
    if available_days is not None and not _valid_available_days(available_days):
        return jsonify({"error": "قيمة available_days غير صحيحة"}), 400
    if available_hours is not None and not _valid_available_hours(available_hours):
        return jsonify({"error": "قيمة available_hours غير صحيحة"}), 400
    if name is not None and not name.strip():
        return jsonify({"error": "name لا يمكن أن يكون فارغاً"}), 400
    if specialty is not None and not specialty.strip():
        return jsonify({"error": "specialty لا يمكن أن يكون فارغاً"}), 400

    db = get_db()
    if not db.execute("SELECT 1 FROM doctor WHERE Doctor_ID = ?", (doctor_id,)).fetchone():
        return jsonify({"error": "Doctor not found"}), 404

    column_map = {
        "Available_Days": available_days,
        "Available_Hours": available_hours,
        "Doctor_Name": name.strip() if name is not None else None,
        "Doctor_Name_EN": name_en,
        "Specialization": specialty.strip() if specialty is not None else None,
        "Building": building,
        "Floor": floor,
        "Is_Active": (1 if is_active else 0) if is_active is not None else None,
    }
    fields, values = [], []
    for column, value in column_map.items():
        if value is not None:
            fields.append(f"{column} = ?")
            values.append(value)
    values.append(doctor_id)
    db.execute(f"UPDATE doctor SET {', '.join(fields)} WHERE Doctor_ID = ?", values)
    db.commit()
    _audit("update_doctor", doctor_id)

    updated = db.execute(f"SELECT {_DOCTOR_FIELDS} FROM doctor WHERE Doctor_ID = ?", (doctor_id,)).fetchone()
    return jsonify({"doctor": dict(updated)})


@staff_bp.route("/staff/doctors/<int:doctor_id>", methods=["DELETE"])
@require_staff_auth
def staff_delete_doctor(doctor_id):
    """Soft delete (Is_Active=0) — see the module-level comment above this
    section. Every patient-facing doctor query already filters on
    Is_Active=1, so a deactivated doctor stops appearing in booking/
    listings immediately, but chatbot_booking rows referencing them (and
    the doctor row itself) are never touched."""
    db = get_db()
    if not db.execute("SELECT 1 FROM doctor WHERE Doctor_ID = ?", (doctor_id,)).fetchone():
        return jsonify({"error": "Doctor not found"}), 404
    db.execute("UPDATE doctor SET Is_Active = 0 WHERE Doctor_ID = ?", (doctor_id,))
    db.commit()
    _audit("delete_doctor", doctor_id)
    return jsonify({"ok": True})


# ── FAQ admin — chatbot/db.py:search_faq_ranked() reads the faq table live,
# so an edit here takes effect on the very next chat message, nothing to
# cache-bust. Hard delete is fine here (unlike doctors) - no other table
# has a foreign key into faq. Once this exists, the live table (not
# data/seed_db.py's hardcoded FAQ list) is the real source of truth -
# seed_db.py's list is bootstrap data for a fresh install only. This is a
# deliberate policy change: CLAUDE.md previously said the opposite,
# specifically because live-vs-seed drift caused a real bug once before
# this endpoint existed to make live edits an expected, routine thing.
@staff_bp.route("/staff/faq", methods=["POST"])
@require_staff_auth
def staff_create_faq():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    answer   = (data.get("answer") or "").strip()
    keywords = (data.get("keywords") or "").strip() or None
    category = (data.get("category") or "").strip() or None

    if not question:
        return jsonify({"error": "question مطلوب"}), 400
    if not answer:
        return jsonify({"error": "answer مطلوب"}), 400

    db = get_db()
    # Found live (2026-10-16, 6-agent QA sweep, agent 4): no check at all
    # before insert — the same question could be added any number of times,
    # each competing with the others during FAQ search ranking.
    existing = db.execute(
        "SELECT id FROM faq WHERE LOWER(TRIM(question)) = LOWER(TRIM(?))", (question,)
    ).fetchone()
    if existing:
        return jsonify({"error": "هذا السؤال موجود بالفعل في الأسئلة الشائعة"}), 409

    cur = db.execute(
        "INSERT INTO faq (question, answer, keywords, category) VALUES (?, ?, ?, ?)",
        (question, answer, keywords, category),
    )
    db.commit()
    faq_id = cur.lastrowid
    _audit("create_faq", faq_id)

    created = db.execute("SELECT id, question, answer, keywords, category FROM faq WHERE id = ?", (faq_id,)).fetchone()
    return jsonify({"faq": dict(created)}), 201


@staff_bp.route("/staff/faq/<int:faq_id>", methods=["PATCH"])
@require_staff_auth
def staff_update_faq(faq_id):
    data = request.get_json(silent=True) or {}
    question = data.get("question")
    answer   = data.get("answer")
    keywords = data.get("keywords")
    category = data.get("category")

    if all(v is None for v in (question, answer, keywords, category)):
        return jsonify({"error": "لا يوجد حقل لتحديثه"}), 400
    if question is not None and not question.strip():
        return jsonify({"error": "question لا يمكن أن يكون فارغاً"}), 400
    if answer is not None and not answer.strip():
        return jsonify({"error": "answer لا يمكن أن يكون فارغاً"}), 400

    db = get_db()
    if not db.execute("SELECT 1 FROM faq WHERE id = ?", (faq_id,)).fetchone():
        return jsonify({"error": "Not found"}), 404

    column_map = {
        "question": question.strip() if question is not None else None,
        "answer": answer.strip() if answer is not None else None,
        "keywords": keywords,
        "category": category,
    }
    fields, values = [], []
    for column, value in column_map.items():
        if value is not None:
            fields.append(f"{column} = ?")
            values.append(value)
    values.append(faq_id)
    db.execute(f"UPDATE faq SET {', '.join(fields)} WHERE id = ?", values)
    db.commit()
    _audit("update_faq", faq_id)

    updated = db.execute("SELECT id, question, answer, keywords, category FROM faq WHERE id = ?", (faq_id,)).fetchone()
    return jsonify({"faq": dict(updated)})


@staff_bp.route("/staff/faq/<int:faq_id>", methods=["DELETE"])
@require_staff_auth
def staff_delete_faq(faq_id):
    db = get_db()
    if not db.execute("SELECT 1 FROM faq WHERE id = ?", (faq_id,)).fetchone():
        return jsonify({"error": "Not found"}), 404
    db.execute("DELETE FROM faq WHERE id = ?", (faq_id,))
    db.commit()
    _audit("delete_faq", faq_id)
    return jsonify({"ok": True})
