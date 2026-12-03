"""
Exercises GET /staff/conversations[/<id>], POST /staff/annotations, and
GET /staff/annotations/export via app.test_client(). Writes directly to
chat_feedback (encrypted, matching its real storage format) rather than
running a full chat() session, since this file is about the annotation
tool's own logic, not the pipeline.
"""
import uuid

from chatbot.crypto import encrypt
from chatbot.db import get_db

_SESSION = f"annotation-test-{uuid.uuid4().hex[:8]}"


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": "admin", "password": "Admin@2026"}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _insert_feedback(session_id, user_message, intent, tier="2"):
    db = get_db()
    cur = db.execute(
        "INSERT INTO chat_feedback (session_id, user_message, bot_reply, tier, intent, confidence) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (session_id, encrypt(user_message), encrypt("رد تجريبي"), tier, intent, 0.9),
    )
    db.commit()
    return cur.lastrowid


def _cleanup(session_id, feedback_ids):
    db = get_db()
    for fid in feedback_ids:
        db.execute("DELETE FROM annotations WHERE chat_feedback_id = ?", (fid,))
    db.execute("DELETE FROM chat_feedback WHERE session_id = ?", (session_id,))
    db.commit()


def test_conversations_requires_staff_token():
    resp = _client().get("/staff/conversations")
    assert resp.status_code == 401


def test_conversations_lists_session_with_decrypted_preview():
    sid = f"{_SESSION}-list"
    fid = _insert_feedback(sid, "أبغى أحجز موعد", "book_appointment")
    try:
        c = _client()
        resp = c.get("/staff/conversations", headers=_headers(c))
        assert resp.status_code == 200
        convs = resp.get_json()["conversations"]
        row = next(x for x in convs if x["session_id"] == sid)
        assert row["preview"] == "أبغى أحجز موعد"
        assert row["turn_count"] == 1
    finally:
        _cleanup(sid, [fid])


def test_conversation_detail_decrypts_turns():
    sid = f"{_SESSION}-detail"
    fid = _insert_feedback(sid, "متى ساعات العمل", "working_hours")
    try:
        c = _client()
        resp = c.get(f"/staff/conversations/{sid}", headers=_headers(c))
        assert resp.status_code == 200
        turns = resp.get_json()["turns"]
        assert turns[0]["user_message"] == "متى ساعات العمل"
        assert turns[0]["intent"] == "working_hours"
        assert turns[0]["corrected_intent"] is None
    finally:
        _cleanup(sid, [fid])


def test_conversation_detail_unknown_session_is_404():
    c = _client()
    resp = c.get("/staff/conversations/definitely-not-a-real-session", headers=_headers(c))
    assert resp.status_code == 404


def test_create_annotation_and_reflected_in_detail():
    sid = f"{_SESSION}-annotate"
    fid = _insert_feedback(sid, "ابي دكتور عظام", "doctor_info")
    try:
        c = _client()
        headers = _headers(c)
        resp = c.post("/staff/annotations", json={
            "chat_feedback_id": fid, "corrected_intent": "book_appointment",
        }, headers=headers)
        assert resp.status_code == 200

        detail = c.get(f"/staff/conversations/{sid}", headers=headers).get_json()
        assert detail["turns"][0]["corrected_intent"] == "book_appointment"
    finally:
        _cleanup(sid, [fid])


def test_annotation_missing_fields_rejected():
    c = _client()
    resp = c.post("/staff/annotations", json={}, headers=_headers(c))
    assert resp.status_code == 400


def test_annotation_unknown_feedback_id_is_404():
    c = _client()
    resp = c.post("/staff/annotations", json={
        "chat_feedback_id": 999999999, "corrected_intent": "greeting",
    }, headers=_headers(c))
    assert resp.status_code == 404


def test_emergency_downgrade_requires_confirmation():
    sid = f"{_SESSION}-emergency"
    fid = _insert_feedback(sid, "ما اقدر اتنفس", "emergency", tier="0")
    try:
        c = _client()
        headers = _headers(c)
        resp = c.post("/staff/annotations", json={
            "chat_feedback_id": fid, "corrected_intent": "complaint",
        }, headers=headers)
        assert resp.status_code == 400
        assert resp.get_json()["requires_confirmation"] is True

        # confirmed -> succeeds
        resp2 = c.post("/staff/annotations", json={
            "chat_feedback_id": fid, "corrected_intent": "complaint", "confirm_downgrade": True,
        }, headers=headers)
        assert resp2.status_code == 200
    finally:
        _cleanup(sid, [fid])


def test_emergency_to_emergency_does_not_require_confirmation():
    sid = f"{_SESSION}-emergency-noop"
    fid = _insert_feedback(sid, "ما اقدر اتنفس ابدا", "emergency", tier="0")
    try:
        c = _client()
        resp = c.post("/staff/annotations", json={
            "chat_feedback_id": fid, "corrected_intent": "emergency",
        }, headers=_headers(c))
        assert resp.status_code == 200
    finally:
        _cleanup(sid, [fid])


def test_export_returns_annotated_rows_as_training_data():
    sid = f"{_SESSION}-export"
    fid = _insert_feedback(sid, "ابي دكتور اسنان", "doctor_info")
    try:
        c = _client()
        headers = _headers(c)
        c.post("/staff/annotations", json={
            "chat_feedback_id": fid, "corrected_intent": "book_appointment",
        }, headers=headers)

        resp = c.get("/staff/annotations/export", headers=headers)
        assert resp.status_code == 200
        rows = resp.get_json()["rows"]
        assert {"text": "ابي دكتور اسنان", "intent": "book_appointment"} in rows
    finally:
        _cleanup(sid, [fid])


def test_export_csv_format():
    sid = f"{_SESSION}-csv"
    fid = _insert_feedback(sid, "ابي احجز", "book_appointment")
    try:
        c = _client()
        headers = _headers(c)
        c.post("/staff/annotations", json={
            "chat_feedback_id": fid, "corrected_intent": "book_appointment",
        }, headers=headers)

        resp = c.get("/staff/annotations/export?format=csv", headers=headers)
        assert resp.status_code == 200
        assert resp.content_type.startswith("text/csv")
        assert "text,intent" in resp.get_data(as_text=True)
    finally:
        _cleanup(sid, [fid])


def test_export_csv_sanitizes_formula_injection():
    # Security audit finding H2: row["text"] is raw decrypted patient
    # message text -- a message starting with =/+/-/@ is interpreted as a
    # live formula by Excel/Sheets when this CSV is later opened (CWE-1236).
    sid = f"{_SESSION}-csv-injection"
    fid = _insert_feedback(sid, "=cmd|' /C calc'!A0", "book_appointment")
    try:
        c = _client()
        headers = _headers(c)
        c.post("/staff/annotations", json={
            "chat_feedback_id": fid, "corrected_intent": "book_appointment",
        }, headers=headers)

        resp = c.get("/staff/annotations/export?format=csv", headers=headers)
        body = resp.get_data(as_text=True)
        assert "'=cmd" in body
        assert "\n=cmd" not in body and not body.split("\n")[1].startswith("=cmd")
    finally:
        _cleanup(sid, [fid])


def test_export_csv_leaves_ordinary_text_unaffected():
    sid = f"{_SESSION}-csv-plain"
    fid = _insert_feedback(sid, "ابي دكتور عظام", "book_appointment")
    try:
        c = _client()
        headers = _headers(c)
        c.post("/staff/annotations", json={
            "chat_feedback_id": fid, "corrected_intent": "book_appointment",
        }, headers=headers)

        resp = c.get("/staff/annotations/export?format=csv", headers=headers)
        assert "ابي دكتور عظام" in resp.get_data(as_text=True)
    finally:
        _cleanup(sid, [fid])
