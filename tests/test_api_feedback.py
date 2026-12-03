"""
Exercises POST /feedback via app.test_client(). Regression coverage for the
feedback_id IDOR fix: the vote-update path must be scoped to the session_id
that created the row, not just a guessable autoincrement id.
"""
from chatbot.db import get_db


def _client():
    from api.app import app
    return app.test_client()


def _create_log(c, session_id="test-fb-session-a"):
    resp = c.post("/feedback", json={
        "session_id": session_id,
        "user_message": "مرحبا",
        "bot_reply": "أهلا",
        "meta": {"tier": 1, "intent": "greeting", "confidence": 0.9},
    })
    return resp.get_json()["feedback_id"]


def _cleanup(feedback_id):
    db = get_db()
    db.execute("DELETE FROM chat_feedback WHERE id = ?", (feedback_id,))
    db.commit()


def test_vote_update_requires_session_id():
    c = _client()
    fid = _create_log(c)
    resp = c.post("/feedback", json={"feedback_id": fid, "feedback": "up"})
    assert resp.status_code == 400
    _cleanup(fid)


def test_vote_update_with_wrong_session_id_is_rejected():
    c = _client()
    fid = _create_log(c, session_id="test-fb-owner")
    resp = c.post("/feedback", json={
        "feedback_id": fid,
        "feedback": "down",
        "session_id": "test-fb-attacker",
    })
    assert resp.status_code == 404

    row = get_db().execute("SELECT feedback FROM chat_feedback WHERE id = ?", (fid,)).fetchone()
    assert row["feedback"] is None
    _cleanup(fid)


def test_vote_update_with_matching_session_id_succeeds():
    c = _client()
    fid = _create_log(c, session_id="test-fb-owner-2")
    resp = c.post("/feedback", json={
        "feedback_id": fid,
        "feedback": "up",
        "session_id": "test-fb-owner-2",
    })
    assert resp.status_code == 200
    assert resp.get_json()["ok"] is True

    row = get_db().execute("SELECT feedback FROM chat_feedback WHERE id = ?", (fid,)).fetchone()
    assert row["feedback"] == "up"
    _cleanup(fid)


def test_invalid_meta_fields_are_nulled_not_rejected():
    # Security audit finding H1: an unauthenticated caller could previously
    # plant any tier/intent/confidence value at all -- this is the attacker-
    # controlled input that made the staff-dashboard stored-XSS chain
    # (finding C1) possible. The auto-log call is fire-and-forget from the
    # frontend, so invalid fields are nulled rather than causing a 400.
    c = _client()
    resp = c.post("/feedback", json={
        "session_id": "test-fb-invalid-meta",
        "user_message": "مرحبا",
        "bot_reply": "أهلا",
        "meta": {"tier": 99, "intent": "<script>alert(1)</script>", "confidence": 1.5},
    })
    assert resp.status_code == 200
    fid = resp.get_json()["feedback_id"]
    row = get_db().execute("SELECT tier, intent, confidence FROM chat_feedback WHERE id = ?", (fid,)).fetchone()
    assert row["tier"] is None
    assert row["intent"] is None
    assert row["confidence"] is None
    _cleanup(fid)


def test_valid_meta_fields_are_unaffected():
    c = _client()
    fid = _create_log(c, session_id="test-fb-valid-meta")
    row = get_db().execute("SELECT tier, intent, confidence FROM chat_feedback WHERE id = ?", (fid,)).fetchone()
    # chat_feedback.tier is a TEXT-affinity column (pre-existing schema) --
    # SQLite coerces the stored int to its text representation, same as it
    # always did before this validation step existed.
    assert int(row["tier"]) == 1
    assert row["intent"] == "greeting"
    assert row["confidence"] == 0.9
    _cleanup(fid)


def test_none_intent_is_valid_for_faq_hits():
    # chatbot/pipeline.py legitimately returns intent=None for Tier-1 FAQ
    # hits -- must not be nulled-by-rejection the same way a bad value is.
    c = _client()
    resp = c.post("/feedback", json={
        "session_id": "test-fb-none-intent",
        "user_message": "مرحبا",
        "bot_reply": "أهلا",
        "meta": {"tier": 1, "intent": None, "confidence": 0.8},
    })
    fid = resp.get_json()["feedback_id"]
    row = get_db().execute("SELECT intent FROM chat_feedback WHERE id = ?", (fid,)).fetchone()
    assert row["intent"] is None
    _cleanup(fid)


def test_feedback_is_rate_limited():
    # Security audit finding M3: every sibling /chat* route rate-limits by
    # IP; /feedback never did.
    c = _client()
    fids = []
    saw_429 = False
    for i in range(25):
        resp = c.post("/feedback", json={
            "session_id": f"test-fb-ratelimit-{i}",
            "user_message": "مرحبا",
            "bot_reply": "أهلا",
            "meta": {"tier": 1, "intent": "greeting", "confidence": 0.9},
        })
        if resp.status_code == 429:
            saw_429 = True
            break
        fids.append(resp.get_json()["feedback_id"])
    assert saw_429
    for fid in fids:
        _cleanup(fid)


def test_message_and_reply_are_encrypted_at_rest():
    # PLAN_2026-09-22.md item 2: chat_feedback.user_message/bot_reply are the
    # real, frequently-read/written conversational data path (unlike the
    # unused diagnosis/medical_history text fields) — this is the concrete
    # proof the DB column itself never holds the plaintext.
    c = _client()
    fid = _create_log(c, session_id="test-fb-encryption")
    row = get_db().execute(
        "SELECT user_message, bot_reply FROM chat_feedback WHERE id = ?", (fid,)
    ).fetchone()
    assert row["user_message"] != "مرحبا"
    assert row["bot_reply"] != "أهلا"
    assert "مرحبا" not in row["user_message"]
    _cleanup(fid)
