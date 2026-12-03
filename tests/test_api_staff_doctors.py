"""
Exercises GET /staff/doctors and PATCH /staff/doctors/<id> via
app.test_client() — same staff-login pattern as test_api_analytics.py.
Touches the real seed data/hospital.db (same deliberate exception as other
test_api_*.py files) — every test that mutates a doctor's schedule restores
the original value afterward, since this is real demo data other tests and
manual use rely on.
"""
import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

from chatbot.db import get_db
from chatbot.handlers import _fmt_doctors

_DEMO_USERNAME = "admin"
_DEMO_PASSWORD = "Admin@2026"


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": _DEMO_USERNAME, "password": _DEMO_PASSWORD}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _get_doctor_row(doctor_id: int) -> dict:
    row = get_db().execute(
        "SELECT Doctor_ID, Available_Days, Available_Hours FROM doctor WHERE Doctor_ID = ?", (doctor_id,)
    ).fetchone()
    return dict(row)


def _restore_doctor(original: dict) -> None:
    get_db().execute(
        "UPDATE doctor SET Available_Days = ?, Available_Hours = ? WHERE Doctor_ID = ?",
        (original["Available_Days"], original["Available_Hours"], original["Doctor_ID"]),
    )
    get_db().commit()


def test_list_requires_staff_token():
    resp = _client().get("/staff/doctors")
    assert resp.status_code == 401


def test_patch_requires_staff_token():
    resp = _client().patch("/staff/doctors/1", json={"available_days": "الأحد"})
    assert resp.status_code == 401


def test_wrong_login_password_rejected():
    resp = _client().post("/staff/login", json={"username": _DEMO_USERNAME, "password": "wrong-password"})
    assert resp.status_code == 401


def test_list_returns_all_thirteen():
    # 13 since 2026-10-16: a second باطنية doctor (د. سلطان القرني) added to
    # the seed data — see test_api_directory.py's matching test for why.
    c = _client()
    resp = c.get("/staff/doctors", headers=_headers(c))
    assert resp.status_code == 200
    assert len(resp.get_json()["doctors"]) == 13


def test_patch_unknown_doctor_is_404():
    c = _client()
    resp = c.patch("/staff/doctors/9999", json={"available_days": "الأحد"}, headers=_headers(c))
    assert resp.status_code == 404


def test_patch_rejects_free_text_days():
    original = _get_doctor_row(1)
    c = _client()
    resp = c.patch(
        "/staff/doctors/1", json={"available_days": "كل يوم تقريبا"}, headers=_headers(c)
    )
    assert resp.status_code == 400
    # Rejected before any write — row must be untouched
    assert _get_doctor_row(1) == original


def test_patch_rejects_malformed_hours():
    original = _get_doctor_row(1)
    c = _client()
    resp = c.patch(
        "/staff/doctors/1", json={"available_hours": "من الصبح للمغرب"}, headers=_headers(c)
    )
    assert resp.status_code == 400
    assert _get_doctor_row(1) == original


def test_patch_updates_schedule_and_visible_through_fmt_doctors():
    doctor_id = 1  # د. أحمد الشمري
    original = _get_doctor_row(doctor_id)
    c = _client()
    try:
        resp = c.patch(
            f"/staff/doctors/{doctor_id}",
            json={"available_days": "الجمعة، السبت", "available_hours": "11:00 ص — 6:00 م"},
            headers=_headers(c),
        )
        assert resp.status_code == 200
        updated = resp.get_json()["doctor"]
        assert updated["Available_Days"] == "الجمعة، السبت"
        assert updated["Available_Hours"] == "11:00 ص — 6:00 م"

        # The actual proof: the chatbot's own doctor-listing path picks up
        # the change immediately, with no separate re-seed or cache to bust.
        listing = _fmt_doctors()
        assert "الجمعة، السبت" in listing
        assert "11:00 ص — 6:00 م" in listing
    finally:
        _restore_doctor(original)


def test_patch_accepts_dash_range_day_format():
    # Regression: caught live — seeded data already uses this shape for one
    # doctor ("الأحد — الخميس"), and day_in_range() (chatbot/db.py) accepts
    # it, so the validator must too or it can't round-trip existing data.
    doctor_id = 1
    original = _get_doctor_row(doctor_id)
    c = _client()
    try:
        resp = c.patch(
            f"/staff/doctors/{doctor_id}",
            json={"available_days": "الأحد — الخميس"},
            headers=_headers(c),
        )
        assert resp.status_code == 200
        assert resp.get_json()["doctor"]["Available_Days"] == "الأحد — الخميس"
    finally:
        _restore_doctor(original)


def test_patch_accepts_all_days_sentinel_and_24_hour_sentinel():
    doctor_id = 1
    original = _get_doctor_row(doctor_id)
    c = _client()
    try:
        resp = c.patch(
            f"/staff/doctors/{doctor_id}",
            json={"available_days": "جميع الأيام", "available_hours": "24 ساعة"},
            headers=_headers(c),
        )
        assert resp.status_code == 200
    finally:
        _restore_doctor(original)


def test_updating_a_doctor_schedule_writes_an_audit_log_entry():
    doctor_id = 1
    original = _get_doctor_row(doctor_id)
    c = _client()
    headers = _headers(c)
    try:
        c.patch(f"/staff/doctors/{doctor_id}", json={"available_hours": "24 ساعة"}, headers=headers)
        resp = c.get("/staff/audit-log", headers=headers)
        entries = resp.get_json()["entries"]
        assert any(
            e["action"] == "update_doctor" and e["resource_id"] == str(doctor_id) and e["username"] == _DEMO_USERNAME
            for e in entries
        )
    finally:
        _restore_doctor(original)


# ── Full CRUD (PLAN_PHASE3_SCOPING.md admin panel) ───────────────────────────

def _delete_test_doctor(name: str) -> None:
    get_db().execute("DELETE FROM doctor WHERE Doctor_Name = ?", (name,))
    get_db().commit()


def test_create_requires_staff_token():
    resp = _client().post("/staff/doctors", json={"name": "د. تجريبي"})
    assert resp.status_code == 401


def test_create_requires_name_specialty_days_hours():
    c = _client()
    headers = _headers(c)
    resp = c.post("/staff/doctors", json={}, headers=headers)
    assert resp.status_code == 400
    resp = c.post("/staff/doctors", json={"name": "د. تجريبي"}, headers=headers)
    assert resp.status_code == 400


def test_create_rejects_malformed_schedule_same_as_patch():
    c = _client()
    resp = c.post(
        "/staff/doctors",
        json={"name": "د. تجريبي", "specialty": "باطنية", "available_days": "كل يوم", "available_hours": "24 ساعة"},
        headers=_headers(c),
    )
    assert resp.status_code == 400


def test_create_then_appears_in_listing_and_booking_flow():
    name = "د. تجريبي للاختبار"
    c = _client()
    headers = _headers(c)
    try:
        resp = c.post(
            "/staff/doctors",
            json={
                "name": name, "specialty": "باطنية",
                "available_days": "الأحد، الاثنين", "available_hours": "9:00 ص — 3:00 م",
            },
            headers=headers,
        )
        assert resp.status_code == 201
        created = resp.get_json()["doctor"]
        assert created["Doctor_Name"] == name
        assert created["Is_Active"] == 1

        listing = c.get("/staff/doctors", headers=headers).get_json()["doctors"]
        assert any(d["Doctor_Name"] == name for d in listing)

        # New doctor is immediately visible through the patient-facing path too
        assert name in _fmt_doctors()
    finally:
        _delete_test_doctor(name)


def test_patch_updates_name_specialty_and_location_fields():
    name = "د. تجريبي للتعديل"
    c = _client()
    headers = _headers(c)
    try:
        created = c.post(
            "/staff/doctors",
            json={
                "name": name, "specialty": "باطنية",
                "available_days": "الأحد", "available_hours": "9:00 ص — 3:00 م",
            },
            headers=headers,
        ).get_json()["doctor"]
        doctor_id = created["Doctor_ID"]

        resp = c.patch(
            f"/staff/doctors/{doctor_id}",
            json={"specialty": "عيون", "building": "مبنى B", "floor": "الثاني"},
            headers=headers,
        )
        assert resp.status_code == 200
        updated = resp.get_json()["doctor"]
        assert updated["Specialization"] == "عيون"
        assert updated["Building"] == "مبنى B"
        assert updated["Floor"] == "الثاني"
        assert updated["Doctor_Name"] == name  # untouched fields survive
    finally:
        _delete_test_doctor(name)


def test_patch_rejects_empty_name_and_specialty():
    c = _client()
    headers = _headers(c)
    resp = c.patch("/staff/doctors/1", json={"name": "   "}, headers=headers)
    assert resp.status_code == 400
    resp = c.patch("/staff/doctors/1", json={"specialty": ""}, headers=headers)
    assert resp.status_code == 400


def test_delete_requires_staff_token():
    resp = _client().delete("/staff/doctors/1")
    assert resp.status_code == 401


def test_delete_unknown_doctor_is_404():
    c = _client()
    resp = c.delete("/staff/doctors/9999", headers=_headers(c))
    assert resp.status_code == 404


def test_delete_is_soft_and_hides_doctor_from_patient_facing_listing():
    name = "د. تجريبي للحذف"
    c = _client()
    headers = _headers(c)
    try:
        created = c.post(
            "/staff/doctors",
            json={
                "name": name, "specialty": "باطنية",
                "available_days": "الأحد", "available_hours": "9:00 ص — 3:00 م",
            },
            headers=headers,
        ).get_json()["doctor"]
        doctor_id = created["Doctor_ID"]
        assert name in _fmt_doctors()

        resp = c.delete(f"/staff/doctors/{doctor_id}", headers=headers)
        assert resp.status_code == 200
        assert resp.get_json()["ok"] is True

        # Gone from the patient-facing path...
        assert name not in _fmt_doctors()
        assert not any(d["Doctor_Name"] == name for d in c.get("/doctors").get_json()["doctors"])

        # ...but the row itself, and its Is_Active=0 state, still exist for
        # staff to see (and reactivate) rather than being truly deleted.
        listing = c.get("/staff/doctors", headers=headers).get_json()["doctors"]
        row = next(d for d in listing if d["Doctor_Name"] == name)
        assert row["Is_Active"] == 0

        # Reactivating via the same PATCH endpoint brings it back
        c.patch(f"/staff/doctors/{doctor_id}", json={"is_active": True}, headers=headers)
        assert name in _fmt_doctors()
    finally:
        _delete_test_doctor(name)


def test_deactivating_a_doctor_writes_an_audit_log_entry():
    name = "د. تجريبي لسجل التدقيق"
    c = _client()
    headers = _headers(c)
    try:
        created = c.post(
            "/staff/doctors",
            json={
                "name": name, "specialty": "باطنية",
                "available_days": "الأحد", "available_hours": "9:00 ص — 3:00 م",
            },
            headers=headers,
        ).get_json()["doctor"]
        doctor_id = created["Doctor_ID"]
        c.delete(f"/staff/doctors/{doctor_id}", headers=headers)

        entries = c.get("/staff/audit-log", headers=headers).get_json()["entries"]
        assert any(
            e["action"] == "create_doctor" and e["resource_id"] == str(doctor_id) for e in entries
        )
        assert any(
            e["action"] == "delete_doctor" and e["resource_id"] == str(doctor_id) for e in entries
        )
    finally:
        _delete_test_doctor(name)
