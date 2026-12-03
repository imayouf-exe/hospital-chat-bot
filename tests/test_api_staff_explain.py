"""
Exercises POST /staff/explain via app.test_client(). Uses the real model
(chatbot/explain.py has its own thorough coverage in test_explain.py) — this
file is about the route's auth, validation, and error mapping.
"""


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": "admin", "password": "Admin@2026"}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_requires_staff_token():
    resp = _client().post("/staff/explain", json={"text": "أبغى أحجز موعد"})
    assert resp.status_code == 401


def test_missing_text_rejected():
    c = _client()
    resp = c.post("/staff/explain", json={}, headers=_headers(c))
    assert resp.status_code == 400


def test_returns_real_prediction_and_tokens():
    c = _client()
    resp = c.post("/staff/explain", json={"text": "أبغى أحجز موعد عند دكتور القلب"}, headers=_headers(c))
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["intent"] == "book_appointment"
    assert len(data["tokens"]) > 2


def test_writes_audit_log_entry():
    c = _client()
    headers = _headers(c)
    c.post("/staff/explain", json={"text": "متى ساعات العمل"}, headers=headers)
    entries = c.get("/staff/audit-log", headers=headers).get_json()["entries"]
    assert any(e["action"] == "explain_classification" for e in entries)
