from datetime import datetime, timedelta, timezone

from chatbot.db import get_db
from chatbot.followup import scan_and_create_notifications

_PATIENT_ID = 999001  # doesn't need to be a real patient row for these DB-level tests


def _cleanup():
    db = get_db()
    db.execute("DELETE FROM notifications WHERE patient_id = ?", (_PATIENT_ID,))
    db.execute("DELETE FROM chatbot_booking WHERE patient_phone = '0599993001'")
    db.execute("DELETE FROM tickets WHERE session_id LIKE 'followup-test-%'")
    db.commit()


def _insert_booking(days_from_now, patient_id=_PATIENT_ID, status="معلق"):
    date = (datetime.now(timezone.utc) + timedelta(days=days_from_now)).date().isoformat()
    db = get_db()
    cur = db.execute(
        "INSERT INTO chatbot_booking (patient_name, patient_phone, doctor_name, specialty, "
        "preferred_day, preferred_date, preferred_time, status, patient_id) "
        "VALUES ('x', '0599993001', 'د. تجريبي', 'قلبية وصدرية', 'الأحد', ?, '10:00', ?, ?)",
        (date, status, patient_id),
    )
    db.commit()
    return cur.lastrowid


def _insert_refill_ticket(days_old, patient_id=_PATIENT_ID):
    created_at = (datetime.now(timezone.utc) - timedelta(days=days_old)).strftime("%Y-%m-%d %H:%M:%S")
    db = get_db()
    cur = db.execute(
        "INSERT INTO tickets (session_id, intent, message, patient_id, created_at) "
        "VALUES (?, 'medication_refill', 'أحتاج تجديد وصفتي', ?, ?)",
        (f"followup-test-{days_old}", patient_id, created_at),
    )
    db.commit()
    return cur.lastrowid


def _notification_types():
    rows = get_db().execute(
        "SELECT type FROM notifications WHERE patient_id = ?", (_PATIENT_ID,)
    ).fetchall()
    return [r["type"] for r in rows]


def test_booking_tomorrow_creates_appointment_reminder():
    _cleanup()
    try:
        _insert_booking(1)
        scan_and_create_notifications()
        assert "appointment_reminder" in _notification_types()
    finally:
        _cleanup()


def test_booking_far_in_future_creates_no_reminder():
    _cleanup()
    try:
        _insert_booking(20)
        scan_and_create_notifications()
        assert "appointment_reminder" not in _notification_types()
    finally:
        _cleanup()


def test_cancelled_booking_tomorrow_creates_no_reminder():
    _cleanup()
    try:
        _insert_booking(1, status="ملغي")
        scan_and_create_notifications()
        assert "appointment_reminder" not in _notification_types()
    finally:
        _cleanup()


def test_past_booking_creates_post_visit_checkin():
    _cleanup()
    try:
        _insert_booking(-5)
        scan_and_create_notifications()
        assert "post_visit_checkin" in _notification_types()
    finally:
        _cleanup()


def test_long_past_booking_creates_no_checkin():
    _cleanup()
    try:
        _insert_booking(-20)
        scan_and_create_notifications()
        assert "post_visit_checkin" not in _notification_types()
    finally:
        _cleanup()


def test_anonymous_booking_creates_no_notification():
    _cleanup()
    try:
        _insert_booking(1, patient_id=None)
        scan_and_create_notifications()
        assert _notification_types() == []
    finally:
        _cleanup()


def test_old_refill_ticket_creates_followup():
    _cleanup()
    try:
        _insert_refill_ticket(35)
        scan_and_create_notifications()
        assert "refill_followup" in _notification_types()
    finally:
        _cleanup()


def test_recent_refill_ticket_creates_no_followup():
    _cleanup()
    try:
        _insert_refill_ticket(5)
        scan_and_create_notifications()
        assert "refill_followup" not in _notification_types()
    finally:
        _cleanup()


def test_scan_is_idempotent_no_duplicate_rows():
    _cleanup()
    try:
        _insert_booking(1)
        scan_and_create_notifications()
        scan_and_create_notifications()
        rows = get_db().execute(
            "SELECT COUNT(*) FROM notifications WHERE patient_id = ? AND type = 'appointment_reminder'",
            (_PATIENT_ID,),
        ).fetchone()[0]
        assert rows == 1
    finally:
        _cleanup()
