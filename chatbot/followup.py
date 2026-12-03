from datetime import datetime, timedelta, timezone

from chatbot.db import get_db
from chatbot.logging_config import get_logger

logger = get_logger("followup")

_REFILL_FOLLOWUP_DAYS = 30
_SQLITE_TS = "%Y-%m-%d %H:%M:%S"  # matches SQLite CURRENT_TIMESTAMP's UTC format


def scan_and_create_notifications() -> int:
    """Idempotent — safe to call repeatedly (UNIQUE constraint on
    notifications prevents duplicate rows for the same booking/ticket).
    Called periodically by api/app.py's APScheduler job. Returns how many
    new notifications were created this run.

    Deliberately in-app only, checked next time the patient opens the chat
    (GET /auth/me/notifications) — no SMS/push/email provider exists or is
    pretended to exist here. Never estimates medication depletion dates or
    asks about symptoms (that would be practicing medicine) — the refill
    follow-up is a generic "it's been a while, message us if you need
    another one" nudge, not a dosage-based prediction."""
    db = get_db()
    now = datetime.now(timezone.utc)
    created = 0

    # Appointment reminders: bookings with a linked account, preferred_date
    # within the next 24h, not cancelled.
    today = now.date().isoformat()
    window_end = (now + timedelta(hours=24)).date().isoformat()
    for r in db.execute(
        "SELECT id, patient_id, doctor_name, specialty, preferred_date, preferred_time "
        "FROM chatbot_booking WHERE patient_id IS NOT NULL AND status != 'ملغي' "
        "AND preferred_date BETWEEN ? AND ?",
        (today, window_end),
    ).fetchall():
        message = (
            f"تذكير: لديك موعد مع {r['doctor_name']} ({r['specialty']}) "
            f"بتاريخ {r['preferred_date']} الساعة {r['preferred_time'] or '—'}."
        )
        cur = db.execute(
            "INSERT OR IGNORE INTO notifications (patient_id, type, message, related_type, related_id) "
            "VALUES (?, 'appointment_reminder', ?, 'booking', ?)",
            (r["patient_id"], message, r["id"]),
        )
        created += cur.rowcount

    # Post-visit check-ins: bookings whose date passed 1-14 days ago.
    cutoff_start = (now - timedelta(days=14)).date().isoformat()
    cutoff_end = (now - timedelta(days=1)).date().isoformat()
    for r in db.execute(
        "SELECT id, patient_id, doctor_name, specialty FROM chatbot_booking "
        "WHERE patient_id IS NOT NULL AND status != 'ملغي' AND preferred_date BETWEEN ? AND ?",
        (cutoff_start, cutoff_end),
    ).fetchall():
        message = (
            f"نأمل أن تكون زيارتك مع {r['doctor_name']} ({r['specialty']}) قد سارت بشكل جيد. "
            "إذا كان لديك أي استفسار أو تحتاج متابعة، تواصل معنا في أي وقت."
        )
        cur = db.execute(
            "INSERT OR IGNORE INTO notifications (patient_id, type, message, related_type, related_id) "
            "VALUES (?, 'post_visit_checkin', ?, 'booking', ?)",
            (r["patient_id"], message, r["id"]),
        )
        created += cur.rowcount

    # Refill follow-ups: medication_refill tickets at least 30 days old.
    cutoff = (now - timedelta(days=_REFILL_FOLLOWUP_DAYS)).strftime(_SQLITE_TS)
    for r in db.execute(
        "SELECT id, patient_id FROM tickets WHERE intent = 'medication_refill' "
        "AND patient_id IS NOT NULL AND created_at <= ?",
        (cutoff,),
    ).fetchall():
        message = (
            "مرت فترة منذ آخر طلب تجديد وصفة لك. إذا احتجت تجديد وصفتك مرة أخرى، "
            "اكتب \"تجديد وصفة\" في أي وقت."
        )
        cur = db.execute(
            "INSERT OR IGNORE INTO notifications (patient_id, type, message, related_type, related_id) "
            "VALUES (?, 'refill_followup', ?, 'ticket', ?)",
            (r["patient_id"], message, r["id"]),
        )
        created += cur.rowcount

    db.commit()
    if created:
        logger.info("notifications_created", extra={"count": created})
    return created
