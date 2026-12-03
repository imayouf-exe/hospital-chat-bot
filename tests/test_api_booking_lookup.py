"""
Exercises POST /booking/lookup via app.test_client(). Same deliberate
real-DB exception as test_api_auth.py/test_booking_flow.py — booking_code
uniqueness and phone-scoped queries need real rows to mean anything.

Regression coverage for the phone-only PII disclosure fix: a phone number
alone must never return doctor/specialty/date, only booking_code + status.
Full details require booking_code + phone together.
"""
from chatbot.db import get_db

_TEST_PHONE = "0599992001"


def _cleanup():
    db = get_db()
    db.execute("DELETE FROM chatbot_booking WHERE patient_phone = ?", (_TEST_PHONE,))
    db.commit()


def _seed_booking(booking_code="99001"):
    db = get_db()
    db.execute(
        "INSERT INTO chatbot_booking "
        "(patient_name, patient_phone, doctor_name, specialty, preferred_date, preferred_day, booking_code) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("Lookup Test Patient", _TEST_PHONE, "د. تجريبي", "باطنية", "2026-10-01", "الخميس", booking_code),
    )
    db.commit()


def _client():
    from api.app import app
    return app.test_client()


def test_phone_alone_returns_status_only_not_full_details():
    _cleanup()
    _seed_booking()
    c = _client()
    resp = c.post("/booking/lookup", json={"phone": _TEST_PHONE})
    data = resp.get_json()
    assert data["count"] == 1
    booking = data["bookings"][0]
    assert set(booking.keys()) == {"booking_code", "status"}
    assert "doctor_name" not in booking
    assert "specialty" not in booking
    assert "preferred_date" not in booking
    _cleanup()


def test_booking_code_and_phone_together_returns_full_details():
    _cleanup()
    _seed_booking(booking_code="99002")
    c = _client()
    resp = c.post("/booking/lookup", json={"phone": _TEST_PHONE, "booking_code": "99002"})
    data = resp.get_json()
    assert data["count"] == 1
    booking = data["bookings"][0]
    assert booking["doctor_name"] == "د. تجريبي"
    assert booking["specialty"] == "باطنية"
    _cleanup()


def test_booking_code_alone_returns_status_only():
    _cleanup()
    _seed_booking(booking_code="99003")
    c = _client()
    resp = c.post("/booking/lookup", json={"booking_code": "99003"})
    data = resp.get_json()
    assert data["count"] == 1
    booking = data["bookings"][0]
    assert set(booking.keys()) == {"booking_code", "status"}
    _cleanup()


def test_mismatched_phone_and_code_returns_nothing():
    _cleanup()
    _seed_booking(booking_code="99004")
    c = _client()
    resp = c.post("/booking/lookup", json={"phone": "0500000000", "booking_code": "99004"})
    data = resp.get_json()
    assert data["count"] == 0
    _cleanup()
