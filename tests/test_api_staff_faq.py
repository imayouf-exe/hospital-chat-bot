"""
Exercises POST/PATCH/DELETE /staff/faq via app.test_client() — same
staff-login pattern as test_api_staff_doctors.py. Touches the real seed
data/hospital.db; every test cleans up the rows it creates so
test_api_directory.py's "all 52" assertion stays stable regardless of run
order.
"""
import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

from chatbot.db import get_db, search_faq_ranked

_DEMO_USERNAME = "admin"
_DEMO_PASSWORD = "Admin@2026"
_TEST_QUESTION = "هل يوجد سؤال تجريبي للاختبار"


def _client():
    from api.app import app
    return app.test_client()


def _headers(c):
    token = c.post("/staff/login", json={"username": _DEMO_USERNAME, "password": _DEMO_PASSWORD}).get_json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _delete_test_faq() -> None:
    get_db().execute("DELETE FROM faq WHERE question = ?", (_TEST_QUESTION,))
    get_db().commit()


def test_create_requires_staff_token():
    resp = _client().post("/staff/faq", json={"question": _TEST_QUESTION, "answer": "نعم"})
    assert resp.status_code == 401


def test_create_requires_question_and_answer():
    c = _client()
    headers = _headers(c)
    resp = c.post("/staff/faq", json={"answer": "نعم"}, headers=headers)
    assert resp.status_code == 400
    resp = c.post("/staff/faq", json={"question": _TEST_QUESTION}, headers=headers)
    assert resp.status_code == 400


def test_create_then_appears_in_public_directory_and_is_searchable():
    c = _client()
    headers = _headers(c)
    try:
        resp = c.post(
            "/staff/faq",
            json={"question": _TEST_QUESTION, "answer": "نعم، هذا سؤال تجريبي", "keywords": "تجريبي,اختبار", "category": "اختبار"},
            headers=headers,
        )
        assert resp.status_code == 201
        created = resp.get_json()["faq"]
        assert created["question"] == _TEST_QUESTION

        public = c.get("/faq").get_json()["faq"]
        assert any(f["question"] == _TEST_QUESTION for f in public)

        # search_faq_ranked() reads the table live — no cache to bust
        results = search_faq_ranked(_TEST_QUESTION, limit=1)
        assert results and results[0]["question"] == _TEST_QUESTION
    finally:
        _delete_test_faq()


# Found live (2026-10-16, 6-agent QA sweep, agent 4): no duplicate check at
# all before insert — the same question could be added any number of times.
def test_create_rejects_exact_duplicate_question():
    c = _client()
    headers = _headers(c)
    try:
        first = c.post(
            "/staff/faq", json={"question": _TEST_QUESTION, "answer": "نعم"}, headers=headers
        )
        assert first.status_code == 201

        dup = c.post(
            "/staff/faq", json={"question": _TEST_QUESTION, "answer": "إجابة مختلفة"}, headers=headers
        )
        assert dup.status_code == 409

        # Case/whitespace variants of the same question are caught too.
        dup2 = c.post(
            "/staff/faq", json={"question": f"  {_TEST_QUESTION}  ", "answer": "إجابة ثالثة"}, headers=headers
        )
        assert dup2.status_code == 409
    finally:
        _delete_test_faq()


def test_patch_updates_answer_and_category():
    c = _client()
    headers = _headers(c)
    try:
        created = c.post(
            "/staff/faq", json={"question": _TEST_QUESTION, "answer": "الإجابة الأولى"}, headers=headers
        ).get_json()["faq"]

        resp = c.patch(
            f"/staff/faq/{created['id']}",
            json={"answer": "الإجابة المحدثة", "category": "فئة جديدة"},
            headers=headers,
        )
        assert resp.status_code == 200
        updated = resp.get_json()["faq"]
        assert updated["answer"] == "الإجابة المحدثة"
        assert updated["category"] == "فئة جديدة"
        assert updated["question"] == _TEST_QUESTION  # untouched field survives
    finally:
        _delete_test_faq()


def test_patch_unknown_faq_is_404():
    c = _client()
    resp = c.patch("/staff/faq/999999", json={"answer": "x"}, headers=_headers(c))
    assert resp.status_code == 404


def test_patch_rejects_empty_question_and_answer():
    c = _client()
    headers = _headers(c)
    try:
        created = c.post(
            "/staff/faq", json={"question": _TEST_QUESTION, "answer": "إجابة"}, headers=headers
        ).get_json()["faq"]
        resp = c.patch(f"/staff/faq/{created['id']}", json={"question": "  "}, headers=headers)
        assert resp.status_code == 400
        resp = c.patch(f"/staff/faq/{created['id']}", json={"answer": ""}, headers=headers)
        assert resp.status_code == 400
    finally:
        _delete_test_faq()


def test_delete_requires_staff_token():
    resp = _client().delete("/staff/faq/1")
    assert resp.status_code == 401


def test_delete_unknown_faq_is_404():
    c = _client()
    resp = c.delete("/staff/faq/999999", headers=_headers(c))
    assert resp.status_code == 404


def test_delete_removes_it_from_the_public_directory():
    c = _client()
    headers = _headers(c)
    created = c.post(
        "/staff/faq", json={"question": _TEST_QUESTION, "answer": "إجابة"}, headers=headers
    ).get_json()["faq"]

    resp = c.delete(f"/staff/faq/{created['id']}", headers=headers)
    assert resp.status_code == 200
    assert resp.get_json()["ok"] is True

    public = c.get("/faq").get_json()["faq"]
    assert not any(f["question"] == _TEST_QUESTION for f in public)


def test_create_and_delete_write_audit_log_entries():
    c = _client()
    headers = _headers(c)
    created = c.post(
        "/staff/faq", json={"question": _TEST_QUESTION, "answer": "إجابة"}, headers=headers
    ).get_json()["faq"]
    faq_id = created["id"]
    c.delete(f"/staff/faq/{faq_id}", headers=headers)

    entries = c.get("/staff/audit-log", headers=headers).get_json()["entries"]
    assert any(e["action"] == "create_faq" and e["resource_id"] == str(faq_id) for e in entries)
    assert any(e["action"] == "delete_faq" and e["resource_id"] == str(faq_id) for e in entries)
