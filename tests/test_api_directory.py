"""
Exercises GET /doctors and GET /faq via app.test_client() — public, no auth,
same trust level as /booking/lookup. Touches the real seed data/hospital.db.
"""


def _client():
    from api.app import app
    return app.test_client()


def test_doctors_returns_all_thirteen_with_safe_fields_only():
    # 13 since 2026-10-16: a second باطنية doctor (د. سلطان القرني) was added
    # to the seed data to exercise the multi-doctor-per-specialty picking
    # logic against real data instead of only synthetic unit-test fixtures.
    resp = _client().get("/doctors")
    assert resp.status_code == 200
    doctors = resp.get_json()["doctors"]
    assert len(doctors) == 13

    for d in doctors:
        assert set(d.keys()) == {
            "Doctor_ID", "Doctor_Name", "Doctor_Name_EN", "Specialization",
            "Available_Days", "Available_Hours", "Building", "Floor",
        }
        # Internal-facing fields must never appear in the public directory
        assert "Email" not in d
        assert "Contact" not in d
        assert "License_No" not in d


def test_faq_returns_all_fifty_two():
    resp = _client().get("/faq")
    assert resp.status_code == 200
    faq = resp.get_json()["faq"]
    assert len(faq) == 52
    assert set(faq[0].keys()) == {"id", "question", "answer", "keywords", "category"}
