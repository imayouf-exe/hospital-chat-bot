"""
Exercises the /auth/* Flask routes directly via app.test_client() — touches
the real seed data/hospital.db (same deliberate exception as test_db.py,
test_refill_flow.py, test_persistent_dict.py). Dedicated test-only phone
numbers, reset at the start of each test so repeated runs stay idempotent.
"""
import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

from chatbot.db import get_db


def _reset_patient_auth(phone: str) -> None:
    get_db().execute("UPDATE patient SET Password_Hash = NULL WHERE Phone = ?", (phone,))
    get_db().execute("DELETE FROM patient WHERE Phone = ? AND Patient_Name = 'API Auth Test'", (phone,))
    get_db().commit()


def _client():
    from api.app import app
    return app.test_client()


def test_register_new_patient_then_duplicate_is_rejected():
    phone = "0599990101"
    _reset_patient_auth(phone)
    c = _client()

    resp = c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "API Auth Test"})
    assert resp.status_code == 200
    assert "token" in resp.get_json()
    assert resp.get_json()["name"] == "API Auth Test"

    resp2 = c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "API Auth Test"})
    assert resp2.status_code == 409

    _reset_patient_auth(phone)


def test_register_rejects_short_password():
    phone = "0599990102"
    _reset_patient_auth(phone)
    c = _client()

    resp = c.post("/auth/register", json={"phone": phone, "password": "short", "name": "API Auth Test"})
    assert resp.status_code == 400
    _reset_patient_auth(phone)


# Found live (2026-10-16, 6-agent QA sweep, agent 3): length-only policy
# accepted e.g. "aaaaaaaa"/"12345678" — a minimal letter+digit requirement
# closes the most trivially weak cases without a full strength meter.
def test_register_rejects_letters_only_password():
    phone = "0599990106"
    _reset_patient_auth(phone)
    c = _client()

    resp = c.post("/auth/register", json={"phone": phone, "password": "aaaaaaaa", "name": "API Auth Test"})
    assert resp.status_code == 400
    _reset_patient_auth(phone)


def test_register_rejects_digits_only_password():
    phone = "0599990107"
    _reset_patient_auth(phone)
    c = _client()

    resp = c.post("/auth/register", json={"phone": phone, "password": "12345678", "name": "API Auth Test"})
    assert resp.status_code == 400
    _reset_patient_auth(phone)


def test_register_accepts_letter_and_digit_password():
    phone = "0599990108"
    _reset_patient_auth(phone)
    c = _client()

    resp = c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "API Auth Test"})
    assert resp.status_code == 200
    _reset_patient_auth(phone)


def test_login_success_then_wrong_password():
    phone = "0599990103"
    _reset_patient_auth(phone)
    c = _client()
    c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "API Auth Test"})

    ok = c.post("/auth/login", json={"phone": phone, "password": "testpass123"})
    assert ok.status_code == 200
    assert "token" in ok.get_json()
    assert ok.get_json()["name"] == "API Auth Test"

    bad = c.post("/auth/login", json={"phone": phone, "password": "wrongpass"})
    assert bad.status_code == 401

    _reset_patient_auth(phone)


def test_login_unknown_phone_rejected():
    c = _client()
    resp = c.post("/auth/login", json={"phone": "0500000000", "password": "whatever1"})
    assert resp.status_code == 401


def test_me_bookings_requires_token():
    c = _client()
    resp = c.get("/auth/me/bookings")
    assert resp.status_code == 401


def test_me_bookings_rejects_garbage_token():
    c = _client()
    resp = c.get("/auth/me/bookings", headers={"Authorization": "Bearer not-a-real-token"})
    assert resp.status_code == 401


# Found live (2026-10-20, account/auth testing pass): require_auth/
# require_staff_auth both check the JWT `type` claim explicitly, so a
# staff token (type: "staff") must never work on a patient-only route.
# Confirmed safe before writing this as a permanent regression test —
# worth locking in given both token kinds share one JWT_SECRET.
def test_me_bookings_rejects_a_staff_token():
    c = _client()
    staff_token = c.post("/staff/login", json={"username": "admin", "password": "Admin@2026"}).get_json()["token"]
    resp = c.get("/auth/me/bookings", headers={"Authorization": f"Bearer {staff_token}"})
    assert resp.status_code == 401


# JWT robustness checks -- confirmed safe (PyJWT's own signature/exp
# verification, triggered via decode_token()'s algorithms=["HS256"]
# allowlist), written as permanent regression tests rather than left as
# one-off manual checks.
def test_me_bookings_rejects_a_token_signed_with_the_wrong_secret():
    import jwt as pyjwt
    import time
    forged = pyjwt.encode(
        {"patient_id": 1, "type": "patient", "exp": int(time.time()) + 3600},
        "wrong-secret-also-padded-to-32-bytes", algorithm="HS256",
    )
    resp = _client().get("/auth/me/bookings", headers={"Authorization": f"Bearer {forged}"})
    assert resp.status_code == 401


def test_me_bookings_rejects_an_expired_token():
    import jwt as pyjwt
    import time
    expired = pyjwt.encode(
        {"patient_id": 1, "type": "patient", "exp": int(time.time()) - 10},
        os.environ["JWT_SECRET"], algorithm="HS256",
    )
    resp = _client().get("/auth/me/bookings", headers={"Authorization": f"Bearer {expired}"})
    assert resp.status_code == 401


def test_me_bookings_accepts_valid_token():
    phone = "0599990104"
    _reset_patient_auth(phone)
    c = _client()
    reg = c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "API Auth Test"})
    token = reg.get_json()["token"]

    resp = c.get("/auth/me/bookings", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert resp.get_json() == {"bookings": [], "count": 0}

    _reset_patient_auth(phone)


def _reset_feedback(session_id: str) -> None:
    get_db().execute("DELETE FROM chat_feedback WHERE session_id = ?", (session_id,))
    get_db().commit()


# Found live (2026-10-20, round-2 Category 2 concurrency/identity
# investigation): _claim_anonymous_session() used a client-supplied
# session_id with no proof of ownership at all -- anyone who ever learned
# another user's session_id could retroactively claim their anonymous chat
# history at any later time, no matter how old. Fixed with a time-window
# gate: the claim now only runs when the session shows chat activity
# within the last _CLAIM_WINDOW_MINUTES (30) -- a legitimate "I was
# anonymous, now logging in" flow is always immediate.
def test_register_claims_anonymous_session_with_recent_activity():
    phone = "0599990109"
    sid = "test-claim-recent"
    _reset_patient_auth(phone)
    _reset_feedback(sid)
    c = _client()

    fb = c.post("/feedback", json={
        "session_id": sid, "user_message": "مرحبا", "bot_reply": "أهلاً",
    })
    assert fb.status_code == 200

    reg = c.post("/auth/register", json={
        "phone": phone, "password": "testpass123", "name": "API Auth Test", "session_id": sid,
    })
    assert reg.status_code == 200
    patient_id = reg.get_json()["patient_id"]

    row = get_db().execute(
        "SELECT patient_id FROM chat_feedback WHERE session_id = ?", (sid,)
    ).fetchone()
    assert row["patient_id"] == patient_id

    _reset_patient_auth(phone)
    _reset_feedback(sid)


def test_register_does_not_claim_a_stale_anonymous_session():
    phone = "0599990110"
    sid = "test-claim-stale"
    _reset_patient_auth(phone)
    _reset_feedback(sid)
    c = _client()

    fb = c.post("/feedback", json={
        "session_id": sid, "user_message": "مرحبا", "bot_reply": "أهلاً",
    })
    assert fb.status_code == 200
    # Backdate the row past the claim window -- simulates a session_id that
    # leaked long after the real conversation happened, the exact scenario
    # this fix closes.
    get_db().execute(
        "UPDATE chat_feedback SET created_at = datetime('now', '-45 minutes') WHERE session_id = ?",
        (sid,),
    )
    get_db().commit()

    reg = c.post("/auth/register", json={
        "phone": phone, "password": "testpass123", "name": "API Auth Test", "session_id": sid,
    })
    assert reg.status_code == 200

    row = get_db().execute(
        "SELECT patient_id FROM chat_feedback WHERE session_id = ?", (sid,)
    ).fetchone()
    assert row["patient_id"] is None, "a stale anonymous session was claimed despite no recent activity"

    _reset_patient_auth(phone)
    _reset_feedback(sid)


def test_register_with_unknown_session_id_does_not_error():
    phone = "0599990111"
    _reset_patient_auth(phone)
    c = _client()

    reg = c.post("/auth/register", json={
        "phone": phone, "password": "testpass123", "name": "API Auth Test",
        "session_id": "test-claim-never-existed",
    })
    assert reg.status_code == 200

    _reset_patient_auth(phone)
