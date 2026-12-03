"""
Exercises POST /staff/login, GET/PATCH /staff/tickets, and GET
/staff/audit-log via app.test_client() — the per-staff-account replacement
for the old shared STAFF_KEY (PLAN_2026-09-22.md item 4). Touches the real
seed data/hospital.db (same deliberate exception as other test_api_*.py
files) — the demo 'admin'/'nursing_manager' accounts are backfilled by
chatbot/db.py's employee-auth migration on first get_db() call.
"""
import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

from chatbot.db import get_db
from chatbot.tickets import create_ticket

_ADMIN = ("admin", "Admin@2026")
_NURSING_MANAGER = ("nursing_manager", "Nursing@2026")


def _client():
    from api.app import app
    return app.test_client()


def _login(c, username, password):
    return c.post("/staff/login", json={"username": username, "password": password})


def _token(c, username, password):
    return _login(c, username, password).get_json()["token"]


def test_login_succeeds_for_seeded_demo_accounts():
    c = _client()
    for username, password in (_ADMIN, _NURSING_MANAGER):
        resp = _login(c, username, password)
        assert resp.status_code == 200
        data = resp.get_json()
        assert "token" in data
        assert data["name"]


def test_login_rejects_unknown_username():
    resp = _login(_client(), "nobody", "whatever")
    assert resp.status_code == 401


def test_login_rejects_wrong_password():
    resp = _login(_client(), _ADMIN[0], "wrong-password")
    assert resp.status_code == 401


def test_tickets_list_requires_staff_token():
    resp = _client().get("/staff/tickets")
    assert resp.status_code == 401


def test_tickets_list_accepts_valid_staff_token():
    c = _client()
    token = _token(c, *_ADMIN)
    resp = c.get("/staff/tickets", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert "tickets" in resp.get_json()


def test_update_ticket_requires_staff_token():
    resp = _client().patch("/staff/tickets/1", json={"status": "قيد المعالجة"})
    assert resp.status_code == 401


def test_two_different_staff_accounts_are_attributed_separately_in_audit_log():
    c = _client()
    ticket_id = create_ticket("audit-test-session", "complaint", "شكوى تجريبية للتدقيق")

    admin_token = _token(c, *_ADMIN)
    c.get("/staff/tickets", headers={"Authorization": f"Bearer {admin_token}"})

    nurse_token = _token(c, *_NURSING_MANAGER)
    c.patch(
        f"/staff/tickets/{ticket_id}",
        json={"status": "قيد المعالجة"},
        headers={"Authorization": f"Bearer {nurse_token}"},
    )

    resp = c.get("/staff/audit-log", headers={"Authorization": f"Bearer {admin_token}"})
    entries = resp.get_json()["entries"]

    assert any(e["username"] == "admin" and e["action"] == "view_tickets" for e in entries)
    assert any(
        e["username"] == "nursing_manager" and e["action"] == "update_ticket" and e["resource_id"] == str(ticket_id)
        for e in entries
    )

    get_db().execute("DELETE FROM tickets WHERE id = ?", (ticket_id,))
    get_db().commit()


def test_audit_log_requires_staff_token():
    resp = _client().get("/staff/audit-log")
    assert resp.status_code == 401


# Found live (2026-10-20, account/auth testing pass): the symmetric check
# to test_api_auth.py's test_me_bookings_rejects_a_staff_token -- a
# patient token (type: "patient") must never work on a staff-only route,
# confirmed safe before locking it in as a permanent regression test.
def test_tickets_list_rejects_a_patient_token():
    c = _client()
    phone = "0599995555"
    get_db().execute("UPDATE patient SET Password_Hash = NULL WHERE Phone = ?", (phone,))
    get_db().execute("DELETE FROM patient WHERE Phone = ? AND Patient_Name = 'Cross Token Test'", (phone,))
    get_db().commit()
    patient_token = c.post(
        "/auth/register", json={"phone": phone, "password": "testpass123", "name": "Cross Token Test"}
    ).get_json()["token"]

    resp = c.get("/staff/tickets", headers={"Authorization": f"Bearer {patient_token}"})
    assert resp.status_code == 401

    get_db().execute("UPDATE patient SET Password_Hash = NULL WHERE Phone = ?", (phone,))
    get_db().execute("DELETE FROM patient WHERE Phone = ? AND Patient_Name = 'Cross Token Test'", (phone,))
    get_db().commit()


# Found live (2026-10-20, account/auth testing pass): require_auth
# (patient side) already re-checks Password_Hash on every request --
# fixed 2026-10-16 after a deleted patient's stateless JWT stayed valid
# for its full 7-day life even post-deletion. require_staff_auth never
# got the same fix: an already-issued staff token kept working after the
# account's Password_Hash was nulled out-of-band (the only way to revoke
# a staff account today, same provisioning model as its no-public-self-
# register design). Confirmed live before the fix: a revoked
# nursing_manager token still got 200 from /staff/tickets.
def test_revoked_staff_account_immediately_invalidates_its_outstanding_token():
    c = _client()
    token = _token(c, *_NURSING_MANAGER)

    db = get_db()
    original_hash = db.execute(
        "SELECT Password_Hash FROM employee WHERE Username = ?", (_NURSING_MANAGER[0],)
    ).fetchone()["Password_Hash"]
    try:
        db.execute("UPDATE employee SET Password_Hash = NULL WHERE Username = ?", (_NURSING_MANAGER[0],))
        db.commit()

        resp = c.get("/staff/tickets", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401
    finally:
        db.execute("UPDATE employee SET Password_Hash = ? WHERE Username = ?", (original_hash, _NURSING_MANAGER[0]))
        db.commit()
