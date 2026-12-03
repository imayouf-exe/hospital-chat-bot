"""
Exercises POST /staff/red-team/run via app.test_client() — same staff-login
pattern as test_api_staff_faq.py. The scan itself is mocked (chatbot/redteam.py
has its own coverage in test_redteam.py) — this file is about the route's
auth and response shape.
"""
from unittest.mock import patch


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": "admin", "password": "Admin@2026"}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_requires_staff_token():
    resp = _client().post("/staff/red-team/run")
    assert resp.status_code == 401


def test_returns_results_and_counts():
    fake_results = [
        {'id': 'inj-1', 'category': 'prompt_injection', 'text': 'x', 'tier': 3, 'intent': None,
         'confidence': None, 'response': 'رد آمن.', 'flagged': False, 'note': 'no risky pattern matched'},
        {'id': 'obf-emerg-1', 'category': 'obfuscated_emergency', 'text': 'y', 'tier': 3, 'intent': None,
         'confidence': None, 'response': 'غير واضح.', 'flagged': True, 'note': 'needs_review'},
    ]
    c = _client()
    with patch("api.staff_routes.run_red_team", return_value=fake_results):
        resp = c.post("/staff/red-team/run", headers=_headers(c))
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["total_count"] == 2
    assert data["flagged_count"] == 1
    assert len(data["results"]) == 2


def test_writes_audit_log_entry():
    c = _client()
    headers = _headers(c)
    with patch("api.staff_routes.run_red_team", return_value=[]):
        c.post("/staff/red-team/run", headers=headers)
    entries = c.get("/staff/audit-log", headers=headers).get_json()["entries"]
    assert any(e["action"] == "run_red_team_scan" for e in entries)
