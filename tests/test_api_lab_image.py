"""
Exercises POST /chat/lab-image via app.test_client(). read_lab_image() itself
is mocked (chatbot/lab_reader.py has its own coverage in test_lab_reader.py)
— this file is about the route's request handling: consent gating, size/
missing-file validation, error mapping, and that a successful analysis lands
in session history.
"""
import io
import uuid
from unittest.mock import patch


def _client():
    from api.app import app
    return app.test_client()


def _consented_session(c) -> str:
    session_id = f"lab-image-test-{uuid.uuid4().hex[:8]}"
    c.post("/chat", json={"message": "مرحبا", "session_id": session_id})
    c.post("/chat", json={"message": "أوافق", "session_id": session_id})
    return session_id


def test_missing_image_field_rejected():
    c = _client()
    resp = c.post("/chat/lab-image", data={"session_id": "x"})
    assert resp.status_code == 400


def test_empty_image_file_rejected():
    c = _client()
    resp = c.post(
        "/chat/lab-image",
        data={"image": (io.BytesIO(b""), "empty.jpg"), "session_id": "x"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_oversized_image_rejected():
    c = _client()
    big = io.BytesIO(b"x" * (10 * 1024 * 1024 + 1))
    resp = c.post(
        "/chat/lab-image",
        data={"image": (big, "big.jpg"), "session_id": "x"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_missing_session_id_rejected():
    c = _client()
    resp = c.post(
        "/chat/lab-image",
        data={"image": (io.BytesIO(b"fake-image-bytes"), "lab.jpg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_unconsented_session_rejected():
    c = _client()
    resp = c.post(
        "/chat/lab-image",
        data={"image": (io.BytesIO(b"fake-image-bytes"), "lab.jpg"), "session_id": f"never-consented-{uuid.uuid4().hex[:8]}"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


# Found live (2026-10-16, 6-agent QA sweep, agent 3): the endpoint trusted
# the client-supplied mimetype with no server-side allowlist check before
# forwarding raw bytes straight to the Gemini vision call.
def test_disallowed_mime_type_rejected():
    c = _client()
    session_id = _consented_session(c)
    resp = c.post(
        "/chat/lab-image",
        data={"image": (io.BytesIO(b"MZ\x90\x00fake-exe-bytes"), "malware.exe"), "session_id": session_id},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_png_mime_type_accepted():
    c = _client()
    session_id = _consented_session(c)
    with patch("api.chat_routes.read_lab_image", return_value="تحليل"):
        resp = c.post(
            "/chat/lab-image",
            data={"image": (io.BytesIO(b"fake-png-bytes"), "lab.png"), "session_id": session_id},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200


def test_gemini_failure_returns_502():
    c = _client()
    session_id = _consented_session(c)
    with patch("api.chat_routes.read_lab_image", side_effect=Exception("boom")):
        resp = c.post(
            "/chat/lab-image",
            data={"image": (io.BytesIO(b"fake-image-bytes"), "lab.jpg"), "session_id": session_id},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 502


def test_empty_analysis_rejected():
    c = _client()
    session_id = _consented_session(c)
    with patch("api.chat_routes.read_lab_image", return_value=""):
        resp = c.post(
            "/chat/lab-image",
            data={"image": (io.BytesIO(b"fake-image-bytes"), "lab.jpg"), "session_id": session_id},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 400


def test_successful_analysis_returned_and_logged_to_history():
    c = _client()
    session_id = _consented_session(c)
    analysis = "الهيموجلوبين: 10 غ/دل (خارج المعدل الطبيعي 12-16 غ/دل).\nهذا استعراض أولي لما هو مطبوع في التقرير فقط، وليس تشخيصاً طبياً."
    with patch("api.chat_routes.read_lab_image", return_value=analysis):
        resp = c.post(
            "/chat/lab-image",
            data={"image": (io.BytesIO(b"fake-image-bytes"), "lab.jpg"), "session_id": session_id},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    assert resp.get_json()["response"] == analysis

    from chatbot import session_store
    history = session_store.get_history(session_id)
    assert history[-1] == {"role": "bot", "text": analysis, "intent": None}
    assert history[-2]["role"] == "user"
    assert history[-2]["intent"] == "lab_image"
