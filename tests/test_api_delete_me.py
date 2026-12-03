"""
Exercises DELETE /auth/me/delete via app.test_client() — same deliberate
real-DB exception as test_api_auth.py/test_api_history.py. Dedicated
test-only phone number, reset at the start of each test.
"""
import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

from chatbot.db import get_db
from chatbot.crypto import encrypt

_TEST_PHONE = "0599993001"


def _reset_patient_auth(phone: str) -> None:
    db = get_db()
    row = db.execute("SELECT Patient_ID FROM patient WHERE Phone = ?", (phone,)).fetchone()
    if row:
        db.execute("DELETE FROM chat_feedback WHERE patient_id = ?", (row["Patient_ID"],))
        db.execute("DELETE FROM triage_log WHERE patient_id = ?", (row["Patient_ID"],))
        db.execute("DELETE FROM notifications WHERE patient_id = ?", (row["Patient_ID"],))
    db.execute("DELETE FROM chatbot_booking WHERE patient_phone = ?", (phone,))
    db.execute("DELETE FROM tickets WHERE patient_phone = ?", (phone,))
    db.execute("UPDATE patient SET Password_Hash = NULL WHERE Phone = ?", (phone,))
    db.execute("DELETE FROM patient WHERE Phone = ? AND Patient_Name = 'API Delete Test'", (phone,))
    db.commit()


def _client():
    from api.app import app
    return app.test_client()


def _register(c, phone):
    resp = c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "API Delete Test"})
    return resp.get_json()


def test_delete_requires_auth():
    c = _client()
    resp = c.delete("/auth/me/delete")
    assert resp.status_code == 401


def test_delete_removes_feedback_bookings_and_tickets_but_keeps_patient_row():
    _reset_patient_auth(_TEST_PHONE)
    c = _client()
    auth = _register(c, _TEST_PHONE)
    token = auth["token"]
    patient_id = auth["patient_id"]
    headers = {"Authorization": f"Bearer {token}"}

    c.post("/feedback", json={
        "session_id": "delete-test-session",
        "user_message": "مرحبا",
        "bot_reply": "أهلا",
        "meta": {"tier": 1, "intent": "greeting", "confidence": 0.9},
    }, headers=headers)

    db = get_db()
    db.execute(
        "INSERT INTO chatbot_booking (patient_name, patient_phone, doctor_name, specialty, booking_code) "
        "VALUES (?, ?, ?, ?, ?)",
        ("API Delete Test", _TEST_PHONE, "د. تجريبي", "باطنية", "88001"),
    )
    db.execute(
        "INSERT INTO tickets (session_id, patient_phone, intent, message) VALUES (?, ?, ?, ?)",
        ("delete-test-session", _TEST_PHONE, "complaint", "شكوى تجريبية"),
    )
    # Security audit finding L3: triage_log/notifications were previously
    # left untouched by this endpoint despite it claiming full erasure.
    db.execute(
        "INSERT INTO triage_log (session_id, patient_id, body_area, symptom, severity, duration) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("delete-test-session", patient_id, encrypt("رأس"), encrypt("صداع"), "خفيف", "يوم"),
    )
    db.execute(
        "INSERT INTO notifications (patient_id, type, message) VALUES (?, ?, ?)",
        (patient_id, "appointment_reminder", "تذكير تجريبي"),
    )
    db.commit()

    resp = c.delete("/auth/me/delete", headers=headers)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["deleted"]["chat_feedback"] >= 1
    assert data["deleted"]["chatbot_booking"] == 1
    assert data["deleted"]["tickets"] == 1
    assert data["deleted"]["triage_log"] == 1
    assert data["deleted"]["notifications"] == 1

    assert get_db().execute(
        "SELECT COUNT(*) AS c FROM chat_feedback WHERE patient_id = ?", (patient_id,)
    ).fetchone()["c"] == 0
    assert get_db().execute(
        "SELECT COUNT(*) AS c FROM chatbot_booking WHERE patient_phone = ?", (_TEST_PHONE,)
    ).fetchone()["c"] == 0
    assert get_db().execute(
        "SELECT COUNT(*) AS c FROM tickets WHERE patient_phone = ?", (_TEST_PHONE,)
    ).fetchone()["c"] == 0
    assert get_db().execute(
        "SELECT COUNT(*) AS c FROM triage_log WHERE patient_id = ?", (patient_id,)
    ).fetchone()["c"] == 0
    assert get_db().execute(
        "SELECT COUNT(*) AS c FROM notifications WHERE patient_id = ?", (patient_id,)
    ).fetchone()["c"] == 0

    # The clinical patient row itself (name/phone/demographics) is the
    # hospital's own record, not "chatbot data" - it must survive.
    row = get_db().execute(
        "SELECT Patient_Name, Phone, Password_Hash FROM patient WHERE Patient_ID = ?", (patient_id,)
    ).fetchone()
    assert row is not None
    assert row["Phone"] == _TEST_PHONE

    # But login access is revoked - deletion disables the account.
    assert row["Password_Hash"] is None
    login_resp = c.post("/auth/login", json={"phone": _TEST_PHONE, "password": "testpass123"})
    assert login_resp.status_code == 401

    # Found live (2026-10-16, 6-agent QA sweep, agent 3): the already-issued
    # token itself (stateless JWT, still cryptographically valid and
    # unexpired) stayed usable for its full 7-day life even after deletion.
    # require_auth() now re-checks Password_Hash on every request, so the
    # same token must be rejected immediately too, not just a fresh login.
    reused_resp = c.get("/auth/me/bookings", headers=headers)
    assert reused_resp.status_code == 401

    _reset_patient_auth(_TEST_PHONE)
