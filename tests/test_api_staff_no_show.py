"""
Exercises GET /staff/bookings/no-show-risk and
PATCH /staff/bookings/<id>/outcome via app.test_client(). The model itself
is tested in test_no_show_model.py — this file is about the routes.
"""
from chatbot.db import get_db

_PHONE = "0599994001"


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": "admin", "password": "Admin@2026"}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _insert_booking(preferred_date="2026-10-01", no_show=None):
    db = get_db()
    cur = db.execute(
        "INSERT INTO chatbot_booking (patient_name, patient_phone, doctor_name, specialty, "
        "preferred_day, preferred_date, preferred_time, status, no_show) "
        "VALUES ('x', ?, 'د. تجريبي', 'باطنية', 'الأحد', ?, '10:00 ص', 'معلق', ?)",
        (_PHONE, preferred_date, no_show),
    )
    db.commit()
    return cur.lastrowid


def _cleanup():
    db = get_db()
    db.execute("DELETE FROM chatbot_booking WHERE patient_phone = ?", (_PHONE,))
    db.commit()


def test_no_show_risk_requires_staff_token():
    resp = _client().get("/staff/bookings/no-show-risk")
    assert resp.status_code == 401


def test_no_show_risk_includes_score_for_pending_booking():
    _cleanup()
    booking_id = _insert_booking()
    try:
        c = _client()
        resp = c.get("/staff/bookings/no-show-risk", headers=_headers(c))
        assert resp.status_code == 200
        rows = resp.get_json()["bookings"]
        row = next(r for r in rows if r["id"] == booking_id)
        assert 0 <= row["no_show_risk"] <= 1
    finally:
        _cleanup()


def test_no_show_risk_excludes_bookings_with_known_outcome():
    _cleanup()
    booking_id = _insert_booking(no_show=0)
    try:
        c = _client()
        resp = c.get("/staff/bookings/no-show-risk", headers=_headers(c))
        rows = resp.get_json()["bookings"]
        assert not any(r["id"] == booking_id for r in rows)
    finally:
        _cleanup()


def test_record_outcome_requires_staff_token():
    resp = _client().patch("/staff/bookings/1/outcome", json={"no_show": True})
    assert resp.status_code == 401


def test_record_outcome_missing_field_rejected():
    c = _client()
    resp = c.patch("/staff/bookings/1/outcome", json={}, headers=_headers(c))
    assert resp.status_code == 400


def test_record_outcome_unknown_booking_is_404():
    c = _client()
    resp = c.patch("/staff/bookings/999999999/outcome", json={"no_show": True}, headers=_headers(c))
    assert resp.status_code == 404


def test_record_outcome_removes_it_from_risk_list():
    _cleanup()
    booking_id = _insert_booking()
    try:
        c = _client()
        headers = _headers(c)
        resp = c.patch(f"/staff/bookings/{booking_id}/outcome", json={"no_show": True}, headers=headers)
        assert resp.status_code == 200

        rows = c.get("/staff/bookings/no-show-risk", headers=headers).get_json()["bookings"]
        assert not any(r["id"] == booking_id for r in rows)

        row = get_db().execute("SELECT no_show FROM chatbot_booking WHERE id = ?", (booking_id,)).fetchone()
        assert row["no_show"] == 1
    finally:
        _cleanup()


def test_writes_audit_log_entries():
    _cleanup()
    booking_id = _insert_booking()
    try:
        c = _client()
        headers = _headers(c)
        c.get("/staff/bookings/no-show-risk", headers=headers)
        c.patch(f"/staff/bookings/{booking_id}/outcome", json={"no_show": False}, headers=headers)
        entries = c.get("/staff/audit-log", headers=headers).get_json()["entries"]
        assert any(e["action"] == "view_no_show_risk" for e in entries)
        assert any(e["action"] == "record_booking_outcome" and e["resource_id"] == str(booking_id) for e in entries)
    finally:
        _cleanup()
