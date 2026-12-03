"""
Exercises POST /staff/analytics/ask via app.test_client(). Gemini itself is
mocked (chatbot/analytics_copilot.py has its own coverage in
test_analytics_copilot.py) — this file is about the route's auth,
validation, and error mapping.
"""
from unittest.mock import patch

from chatbot.analytics_copilot import UnmatchedQuestion


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": "admin", "password": "Admin@2026"}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_requires_staff_token():
    resp = _client().post("/staff/analytics/ask", json={"question": "كم تذكرة مفتوحة؟"})
    assert resp.status_code == 401


def test_missing_question_rejected():
    c = _client()
    resp = c.post("/staff/analytics/ask", json={}, headers=_headers(c))
    assert resp.status_code == 400


def test_returns_answer():
    c = _client()
    with patch("api.staff_routes.ask_analytics", return_value="عدد التذاكر: 5."):
        resp = c.post("/staff/analytics/ask", json={"question": "كم تذكرة؟"}, headers=_headers(c))
    assert resp.status_code == 200
    assert resp.get_json()["answer"] == "عدد التذاكر: 5."


def test_unmatched_question_returns_400_with_message():
    c = _client()
    with patch("api.staff_routes.ask_analytics", side_effect=UnmatchedQuestion("لم أفهم السؤال.")):
        resp = c.post("/staff/analytics/ask", json={"question": "ما لون السماء؟"}, headers=_headers(c))
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "لم أفهم السؤال."


def test_unexpected_error_returns_502():
    c = _client()
    with patch("api.staff_routes.ask_analytics", side_effect=Exception("boom")):
        resp = c.post("/staff/analytics/ask", json={"question": "س"}, headers=_headers(c))
    assert resp.status_code == 502


def test_writes_audit_log_entry():
    c = _client()
    headers = _headers(c)
    with patch("api.staff_routes.ask_analytics", return_value="جواب"):
        c.post("/staff/analytics/ask", json={"question": "كم تذكرة؟"}, headers=headers)
    entries = c.get("/staff/audit-log", headers=headers).get_json()["entries"]
    assert any(e["action"] == "ask_analytics" for e in entries)
