"""
Exercises GET /auth/me/history[/<session_id>] via app.test_client() — same
deliberate real-DB exception as test_api_auth.py. Dedicated test-only phone
number + session_id prefix, reset at the start of each test.
"""
import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

import uuid

from chatbot.db import get_db


def _reset_patient_auth(phone: str) -> None:
    """Also purges chat_feedback tied to this phone's patient_id — otherwise a
    re-registered patient can be handed a recycled SQLite rowid and inherit a
    previous test run's leftover history rows."""
    db = get_db()
    row = db.execute("SELECT Patient_ID FROM patient WHERE Phone = ?", (phone,)).fetchone()
    if row:
        db.execute("DELETE FROM chat_feedback WHERE patient_id = ?", (row["Patient_ID"],))
    db.execute("UPDATE patient SET Password_Hash = NULL WHERE Phone = ?", (phone,))
    db.execute("DELETE FROM patient WHERE Phone = ? AND Patient_Name = 'API History Test'", (phone,))
    db.commit()


def _client():
    from api.app import app
    return app.test_client()


def _register(c, phone):
    resp = c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "API History Test"})
    return resp.get_json()["token"]


def _log_turn(c, token, session_id, user_message="مرحباً", bot_reply="أهلاً"):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return c.post("/feedback", json={
        "session_id": session_id,
        "user_message": user_message,
        "bot_reply": bot_reply,
        "meta": {"tier": 1, "intent": "greeting", "confidence": 0.9, "sources": ["faq"]},
    }, headers=headers)


def test_history_requires_token():
    c = _client()
    resp = c.get("/auth/me/history")
    assert resp.status_code == 401


def test_history_empty_for_new_patient():
    phone = "0599990201"
    _reset_patient_auth(phone)
    c = _client()
    token = _register(c, phone)

    resp = c.get("/auth/me/history", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert resp.get_json() == {"conversations": [], "count": 0}

    _reset_patient_auth(phone)


def test_authenticated_turn_appears_in_history_but_anonymous_does_not():
    phone = "0599990202"
    _reset_patient_auth(phone)
    c = _client()
    token = _register(c, phone)

    own_session = f"test-history-{uuid.uuid4().hex[:8]}"
    anon_session = f"test-history-anon-{uuid.uuid4().hex[:8]}"

    assert _log_turn(c, token, own_session, "أريد حجز موعد").status_code == 200
    assert _log_turn(c, None, anon_session, "سؤال بدون تسجيل دخول").status_code == 200

    resp = c.get("/auth/me/history", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["count"] == 1
    assert data["conversations"][0]["session_id"] == own_session
    assert data["conversations"][0]["preview"] == "أريد حجز موعد"
    assert data["conversations"][0]["turn_count"] == 1

    # The API response is plaintext (decrypted), but the underlying column
    # must not be — proves decrypt() is actually doing something here, not
    # just passing through an already-plaintext value.
    raw = get_db().execute(
        "SELECT user_message FROM chat_feedback WHERE session_id = ?", (own_session,)
    ).fetchone()
    assert raw["user_message"] != "أريد حجز موعد"

    _reset_patient_auth(phone)


def test_history_detail_returns_ordered_turns_and_rejects_other_patients():
    phone_a = "0599990203"
    phone_b = "0599990204"
    _reset_patient_auth(phone_a)
    _reset_patient_auth(phone_b)
    c = _client()
    token_a = _register(c, phone_a)
    token_b = _register(c, phone_b)

    session_id = f"test-history-{uuid.uuid4().hex[:8]}"
    _log_turn(c, token_a, session_id, "الرسالة الأولى", "الرد الأول")
    _log_turn(c, token_a, session_id, "الرسالة الثانية", "الرد الثاني")

    resp = c.get(f"/auth/me/history/{session_id}", headers={"Authorization": f"Bearer {token_a}"})
    assert resp.status_code == 200
    turns = resp.get_json()["turns"]
    assert [t["user_message"] for t in turns] == ["الرسالة الأولى", "الرسالة الثانية"]

    # A different patient can't read someone else's session
    other = c.get(f"/auth/me/history/{session_id}", headers={"Authorization": f"Bearer {token_b}"})
    assert other.status_code == 404

    _reset_patient_auth(phone_a)
    _reset_patient_auth(phone_b)


def test_history_detail_unknown_session_is_404():
    phone = "0599990205"
    _reset_patient_auth(phone)
    c = _client()
    token = _register(c, phone)

    resp = c.get("/auth/me/history/not-a-real-session", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 404

    _reset_patient_auth(phone)


def test_register_claims_pre_login_anonymous_session():
    phone = "0599990206"
    _reset_patient_auth(phone)
    c = _client()

    session_id = f"test-history-{uuid.uuid4().hex[:8]}"
    _log_turn(c, None, session_id, "سؤال قبل تسجيل الدخول")

    resp = c.post("/auth/register", json={
        "phone": phone, "password": "testpass123", "name": "API History Test",
        "session_id": session_id,
    })
    assert resp.status_code == 200
    token = resp.get_json()["token"]

    history = c.get("/auth/me/history", headers={"Authorization": f"Bearer {token}"})
    assert history.get_json()["count"] == 1
    assert history.get_json()["conversations"][0]["session_id"] == session_id

    _reset_patient_auth(phone)


def test_login_claims_pre_login_anonymous_session():
    phone = "0599990207"
    _reset_patient_auth(phone)
    c = _client()
    _register(c, phone)  # no session_id here — nothing to claim yet

    session_id = f"test-history-{uuid.uuid4().hex[:8]}"
    _log_turn(c, None, session_id, "سؤال قبل تسجيل الدخول مرة أخرى")

    resp = c.post("/auth/login", json={"phone": phone, "password": "testpass123", "session_id": session_id})
    assert resp.status_code == 200
    token = resp.get_json()["token"]

    history = c.get("/auth/me/history", headers={"Authorization": f"Bearer {token}"})
    assert history.get_json()["count"] == 1
    assert history.get_json()["conversations"][0]["session_id"] == session_id

    _reset_patient_auth(phone)
