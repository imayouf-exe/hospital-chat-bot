"""
Exercises GET /staff/analytics via app.test_client() — touches the real seed
data/hospital.db (same deliberate exception as test_api_auth.py). Doesn't
assert on exact counts (the DB accumulates real data across the whole
session) — only on response shape and auth gating.
"""
import os
import uuid
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

_DEMO_USERNAME = "admin"
_DEMO_PASSWORD = "Admin@2026"


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": _DEMO_USERNAME, "password": _DEMO_PASSWORD}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_requires_staff_token():
    c = _client()
    resp = c.get("/staff/analytics")
    assert resp.status_code == 401


def test_rejects_wrong_staff_token():
    c = _client()
    resp = c.get("/staff/analytics", headers={"Authorization": "Bearer not-a-real-token"})
    assert resp.status_code == 401


def test_patient_token_rejected_on_staff_route():
    # A patient's JWT must not double as a staff credential even though both
    # are signed with the same JWT_SECRET — the 'type' claim is what keeps
    # them apart, not the endpoint trusting any well-formed token.
    c = _client()
    # Randomized phone: flow_state/patient rows persist in the real SQLite DB
    # across separate test runs, so a fixed phone would 409 ("already
    # registered") the second time this test suite ran — same class of
    # test-isolation bug hit in test_api_voice.py.
    phone = f"059{uuid.uuid4().int % 10**7:07d}"
    try:
        reg = c.post("/auth/register", json={"phone": phone, "password": "testpass123", "name": "Analytics Test"})
        patient_token = reg.get_json()["token"]
        resp = c.get("/staff/analytics", headers={"Authorization": f"Bearer {patient_token}"})
        assert resp.status_code == 401
    finally:
        # Found live (2026-10-16): this created a fresh "Analytics Test"
        # patient row every single run with no cleanup — harmless to any one
        # test, but across the many repeated runs in a real dev session it
        # silently accumulated dozens of throwaway patient rows in the
        # shared dev DB.
        from chatbot.db import get_db
        get_db().execute("DELETE FROM patient WHERE Phone = ?", (phone,))
        get_db().commit()


def test_returns_expected_shape():
    c = _client()
    resp = c.get("/staff/analytics", headers=_headers(c))
    assert resp.status_code == 200
    data = resp.get_json()

    for key in (
        "tier_distribution", "intent_distribution", "confidence_by_tier",
        "feedback_summary", "daily_volume", "hourly_volume",
        "tickets_summary", "bookings_summary",
    ):
        assert key in data

    assert set(data["feedback_summary"].keys()) == {"up", "down", "none"}

    for key in ("total", "by_status", "by_intent", "avg_resolution_hours"):
        assert key in data["tickets_summary"]

    for key in ("total", "by_status", "by_specialty"):
        assert key in data["bookings_summary"]


def test_tier_distribution_counts_are_non_negative_ints():
    c = _client()
    resp = c.get("/staff/analytics", headers=_headers(c))
    for row in resp.get_json()["tier_distribution"]:
        assert isinstance(row["count"], int)
        assert row["count"] >= 0


def test_viewing_analytics_writes_an_audit_log_entry():
    c = _client()
    c.get("/staff/analytics", headers=_headers(c))
    resp = c.get("/staff/audit-log", headers=_headers(c))
    entries = resp.get_json()["entries"]
    assert any(e["action"] == "view_analytics" and e["username"] == _DEMO_USERNAME for e in entries)
