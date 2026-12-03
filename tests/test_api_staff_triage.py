"""
Exercises GET /staff/triage-log via app.test_client() — same staff-login
pattern as test_api_staff_faq.py. Writes directly to triage_log (rather than
running a full chat()/triage_flow session) since this file is only about the
route's auth/decryption/audit behavior, not the flow logic itself (covered
exhaustively in test_triage_flow.py).
"""
from chatbot.crypto import encrypt
from chatbot.db import get_db

_TEST_SESSION = "test-api-staff-triage-session"


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": "admin", "password": "Admin@2026"}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _insert_row():
    db = get_db()
    cur = db.execute(
        "INSERT INTO triage_log "
        "(session_id, patient_id, body_area, symptom, severity, duration, red_flag_triggered, triage_level, recommended_specialty) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (_TEST_SESSION, None, encrypt('الرأس'), encrypt('صداع'), 'خفيف', 'أقل من يوم', 0, 'عادي', 'أعصاب'),
    )
    db.commit()
    return cur.lastrowid


def _cleanup():
    get_db().execute("DELETE FROM triage_log WHERE session_id = ?", (_TEST_SESSION,))
    get_db().commit()


def test_requires_staff_token():
    resp = _client().get("/staff/triage-log")
    assert resp.status_code == 401


def test_returns_decrypted_entries():
    _cleanup()
    _insert_row()
    try:
        c = _client()
        resp = c.get("/staff/triage-log", headers=_headers(c))
        assert resp.status_code == 200
        entries = resp.get_json()["entries"]
        row = next(e for e in entries if e["session_id"] == _TEST_SESSION)
        assert row["body_area"] == 'الرأس'
        assert row["symptom"] == 'صداع'
        assert row["severity"] == 'خفيف'
        assert row["triage_level"] == 'عادي'
        assert row["recommended_specialty"] == 'أعصاب'
        assert row["red_flag_triggered"] == 0
    finally:
        _cleanup()


def test_writes_audit_log_entry():
    c = _client()
    headers = _headers(c)
    c.get("/staff/triage-log", headers=headers)
    entries = c.get("/staff/audit-log", headers=headers).get_json()["entries"]
    assert any(e["action"] == "view_triage_log" for e in entries)
