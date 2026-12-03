"""
Exercises POST /staff/tickets/<id>/summarize via app.test_client(). Gemini
itself is mocked (chatbot/escalation_summary.py has its own coverage in
test_escalation_summary.py) — this file is about the route's auth, caching,
and force-regenerate behavior.
"""
import json
from unittest.mock import patch

from chatbot.db import get_db
from chatbot.tickets import create_ticket


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": "admin", "password": "Admin@2026"}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _cleanup(ticket_id):
    db = get_db()
    db.execute("DELETE FROM tickets WHERE id = ?", (ticket_id,))
    db.commit()


def test_requires_staff_token():
    resp = _client().post("/staff/tickets/1/summarize")
    assert resp.status_code == 401


def test_unknown_ticket_is_404():
    c = _client()
    resp = c.post("/staff/tickets/999999/summarize", headers=_headers(c))
    assert resp.status_code == 404


def test_generates_and_caches_summary():
    ticket_id = create_ticket("sid-x", "complaint", "عندي شكوى بخصوص التأخير")
    c = _client()
    headers = _headers(c)
    fake_summary = {"complaint": "تأخير", "symptoms": [], "duration": None,
                     "severity": None, "bot_actions_taken": [], "unresolved_issues": []}
    try:
        with patch("api.staff_routes.summarize_escalation", return_value=fake_summary) as mock_summarize:
            resp1 = c.post(f"/staff/tickets/{ticket_id}/summarize", headers=headers)
            assert resp1.status_code == 200
            data1 = resp1.get_json()
            assert data1["summary"] == fake_summary
            assert data1["cached"] is False

            # second call should hit the cache, not call Gemini again
            resp2 = c.post(f"/staff/tickets/{ticket_id}/summarize", headers=headers)
            data2 = resp2.get_json()
            assert data2["cached"] is True
            assert mock_summarize.call_count == 1

        row = get_db().execute("SELECT ai_summary FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        assert json.loads(row["ai_summary"]) == fake_summary
    finally:
        _cleanup(ticket_id)


def test_force_regenerates():
    ticket_id = create_ticket("sid-y", "complaint", "شكوى أخرى")
    c = _client()
    headers = _headers(c)
    summary_v1 = {"complaint": "v1", "symptoms": [], "duration": None, "severity": None,
                  "bot_actions_taken": [], "unresolved_issues": []}
    summary_v2 = {**summary_v1, "complaint": "v2"}
    try:
        with patch("api.staff_routes.summarize_escalation", side_effect=[summary_v1, summary_v2]) as mock_summarize:
            c.post(f"/staff/tickets/{ticket_id}/summarize", headers=headers)
            resp = c.post(f"/staff/tickets/{ticket_id}/summarize", json={"force": True}, headers=headers)
            assert resp.get_json()["summary"]["complaint"] == "v2"
            assert mock_summarize.call_count == 2
    finally:
        _cleanup(ticket_id)


def test_gemini_failure_returns_502():
    ticket_id = create_ticket("sid-z", "complaint", "شكوى")
    c = _client()
    headers = _headers(c)
    try:
        with patch("api.staff_routes.summarize_escalation", side_effect=Exception("boom")):
            resp = c.post(f"/staff/tickets/{ticket_id}/summarize", headers=headers)
        assert resp.status_code == 502
    finally:
        _cleanup(ticket_id)


def test_writes_audit_log_entry():
    ticket_id = create_ticket("sid-w", "complaint", "شكوى")
    c = _client()
    headers = _headers(c)
    fake_summary = {"complaint": "x", "symptoms": [], "duration": None,
                     "severity": None, "bot_actions_taken": [], "unresolved_issues": []}
    try:
        with patch("api.staff_routes.summarize_escalation", return_value=fake_summary):
            c.post(f"/staff/tickets/{ticket_id}/summarize", headers=headers)
        entries = c.get("/staff/audit-log", headers=headers).get_json()["entries"]
        assert any(e["action"] == "generate_ticket_summary" and e["resource_id"] == str(ticket_id) for e in entries)
    finally:
        _cleanup(ticket_id)
