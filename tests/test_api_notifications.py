"""
Exercises GET /auth/me/notifications and POST /auth/me/notifications/<id>/dismiss
via app.test_client() — same real-DB pattern as test_api_timeline.py.
"""
import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

from chatbot.db import get_db

_PHONE = "0599992002"


def _reset(phone: str):
    db = get_db()
    row = db.execute("SELECT Patient_ID FROM patient WHERE Phone = ?", (phone,)).fetchone()
    if row:
        db.execute("DELETE FROM notifications WHERE patient_id = ?", (row["Patient_ID"],))
    db.execute("UPDATE patient SET Password_Hash = NULL WHERE Phone = ?", (phone,))
    db.execute("DELETE FROM patient WHERE Phone = ? AND Patient_Name = 'API Notifications Test'", (phone,))
    db.commit()


def _client():
    from api.app import app
    return app.test_client()


def _register(c, phone):
    resp = c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "API Notifications Test"})
    data = resp.get_json()
    return data["token"], data["patient_id"]


def test_requires_auth():
    resp = _client().get("/auth/me/notifications")
    assert resp.status_code == 401


def test_empty_for_new_account():
    _reset(_PHONE)
    c = _client()
    token, _ = _register(c, _PHONE)
    resp = c.get("/auth/me/notifications", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert resp.get_json() == {"notifications": [], "count": 0}
    _reset(_PHONE)


def test_lists_only_undismissed_notifications():
    _reset(_PHONE)
    c = _client()
    token, patient_id = _register(c, _PHONE)
    db = get_db()
    db.execute(
        "INSERT INTO notifications (patient_id, type, message, related_type, related_id, dismissed) "
        "VALUES (?, 'appointment_reminder', 'رسالة تذكير', 'booking', 1, 0)",
        (patient_id,),
    )
    db.execute(
        "INSERT INTO notifications (patient_id, type, message, related_type, related_id, dismissed) "
        "VALUES (?, 'refill_followup', 'رسالة مرفوضة', 'ticket', 1, 1)",
        (patient_id,),
    )
    db.commit()

    resp = c.get("/auth/me/notifications", headers={"Authorization": f"Bearer {token}"})
    data = resp.get_json()
    assert data["count"] == 1
    assert data["notifications"][0]["message"] == "رسالة تذكير"
    _reset(_PHONE)


def test_dismiss_removes_it_from_list():
    _reset(_PHONE)
    c = _client()
    token, patient_id = _register(c, _PHONE)
    headers = {"Authorization": f"Bearer {token}"}
    db = get_db()
    cur = db.execute(
        "INSERT INTO notifications (patient_id, type, message, related_type, related_id) "
        "VALUES (?, 'appointment_reminder', 'رسالة', 'booking', 1)",
        (patient_id,),
    )
    db.commit()
    notif_id = cur.lastrowid

    resp = c.post(f"/auth/me/notifications/{notif_id}/dismiss", headers=headers)
    assert resp.status_code == 200

    after = c.get("/auth/me/notifications", headers=headers).get_json()
    assert after["count"] == 0
    _reset(_PHONE)


def test_dismiss_unknown_id_is_404():
    _reset(_PHONE)
    c = _client()
    token, _ = _register(c, _PHONE)
    resp = c.post("/auth/me/notifications/999999/dismiss", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 404
    _reset(_PHONE)


def test_cannot_dismiss_another_patients_notification():
    _reset(_PHONE)
    _reset("0599992003")
    c = _client()
    token_a, patient_a = _register(c, _PHONE)
    token_b, patient_b = _register(c, "0599992003")
    db = get_db()
    cur = db.execute(
        "INSERT INTO notifications (patient_id, type, message, related_type, related_id) "
        "VALUES (?, 'appointment_reminder', 'رسالة', 'booking', 1)",
        (patient_a,),
    )
    db.commit()
    notif_id = cur.lastrowid

    resp = c.post(f"/auth/me/notifications/{notif_id}/dismiss", headers={"Authorization": f"Bearer {token_b}"})
    assert resp.status_code == 404
    _reset(_PHONE)
    _reset("0599992003")
