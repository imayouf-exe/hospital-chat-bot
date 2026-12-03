"""
Exercises GET /auth/me/timeline via app.test_client() — same real-DB pattern
as test_api_history.py. Dedicated test-only phone number, reset at the
start of each test.
"""
import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

from chatbot.crypto import encrypt
from chatbot.db import get_db

_PHONE = "0599992001"


def _reset(phone: str):
    db = get_db()
    row = db.execute("SELECT Patient_ID FROM patient WHERE Phone = ?", (phone,)).fetchone()
    if row:
        pid = row["Patient_ID"]
        db.execute("DELETE FROM tickets WHERE patient_id = ?", (pid,))
        db.execute("DELETE FROM triage_log WHERE patient_id = ?", (pid,))
    db.execute("DELETE FROM chatbot_booking WHERE patient_phone = ?", (phone,))
    db.execute("UPDATE patient SET Password_Hash = NULL WHERE Phone = ?", (phone,))
    db.execute("DELETE FROM patient WHERE Phone = ? AND Patient_Name = 'API Timeline Test'", (phone,))
    db.commit()


def _client():
    from api.app import app
    return app.test_client()


def _register(c, phone):
    resp = c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "API Timeline Test"})
    data = resp.get_json()
    return data["token"], data["patient_id"]


def test_empty_timeline_for_new_account():
    _reset(_PHONE)
    c = _client()
    token, _ = _register(c, _PHONE)
    resp = c.get("/auth/me/timeline", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert resp.get_json() == {"events": [], "count": 0}
    _reset(_PHONE)


def test_requires_auth():
    resp = _client().get("/auth/me/timeline")
    assert resp.status_code == 401


def test_aggregates_booking_ticket_and_triage_events():
    _reset(_PHONE)
    c = _client()
    token, patient_id = _register(c, _PHONE)
    db = get_db()

    db.execute(
        "INSERT INTO chatbot_booking (patient_name, patient_phone, doctor_name, specialty, "
        "preferred_day, preferred_date, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, '2026-09-20 10:00:00')",
        ("x", _PHONE, "د. تجريبي", "قلبية وصدرية", "الأحد", "2026-09-21", "معلق"),
    )
    db.execute(
        "INSERT INTO tickets (session_id, patient_id, intent, message, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, '2026-09-21 11:00:00')",
        ("timeline-test-session", patient_id, "medication_refill", "أحتاج تجديد وصفتي", "مفتوح"),
    )
    db.execute(
        "INSERT INTO triage_log (session_id, patient_id, body_area, symptom, severity, duration, "
        "red_flag_triggered, triage_level, recommended_specialty, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-09-22 09:00:00')",
        ("timeline-test-session", patient_id, encrypt("الرأس"), encrypt("صداع"), "خفيف", "أقل من يوم", 0, "عادي", "أعصاب"),
    )
    db.commit()

    resp = c.get("/auth/me/timeline", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["count"] == 3

    types = {e["type"] for e in data["events"]}
    assert types == {"booking", "refill", "triage"}

    # newest first
    assert [e["type"] for e in data["events"]] == ["triage", "refill", "booking"]

    booking_event = next(e for e in data["events"] if e["type"] == "booking")
    assert "د. تجريبي" in booking_event["title"]

    triage_event = next(e for e in data["events"] if e["type"] == "triage")
    assert "الرأس" in triage_event["detail"]
    assert "صداع" in triage_event["detail"]

    _reset(_PHONE)


def test_red_flag_triage_event_shows_emergency_not_level():
    _reset(_PHONE)
    c = _client()
    token, patient_id = _register(c, _PHONE)
    db = get_db()
    db.execute(
        "INSERT INTO triage_log (session_id, patient_id, body_area, symptom, severity, duration, "
        "red_flag_triggered, triage_level, recommended_specialty, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-09-22 09:00:00')",
        ("timeline-test-redflag", patient_id, encrypt("الصدر"), encrypt("ألم في الصدر"), "شديد", "أقل من يوم", 1, None, None),
    )
    db.commit()

    resp = c.get("/auth/me/timeline", headers={"Authorization": f"Bearer {token}"})
    event = resp.get_json()["events"][0]
    assert "طوارئ" in event["detail"]

    _reset(_PHONE)
