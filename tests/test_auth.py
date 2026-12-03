import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")

from unittest.mock import patch
from chatbot.auth import hash_password, verify_password, issue_token, decode_token


def test_password_hash_roundtrip():
    h = hash_password("correct-horse-battery-staple")
    assert verify_password("correct-horse-battery-staple", h) is True


def test_password_hash_rejects_wrong_password():
    h = hash_password("correct-horse-battery-staple")
    assert verify_password("wrong-password", h) is False


def test_password_hash_is_not_plaintext():
    h = hash_password("correct-horse-battery-staple")
    assert h != "correct-horse-battery-staple"


def test_token_roundtrip():
    token = issue_token(patient_id=42)
    payload = decode_token(token)
    assert payload is not None
    assert payload["patient_id"] == 42


def test_decode_token_rejects_garbage():
    assert decode_token("not-a-real-token") is None


def test_decode_token_rejects_tampered_token():
    token = issue_token(patient_id=1)
    tampered = token[:-1] + ("A" if token[-1] != "A" else "B")
    assert decode_token(tampered) is None


# Found live (2026-10-16, 6-agent QA sweep, agent 3): _secret() raises a bare
# RuntimeError (not a jwt.PyJWTError) when JWT_SECRET is missing — the exact
# failure mode behind the JWT_SECRET incident earlier this session — so this
# crashed every call site with a raw 500 instead of decode_token's normal
# "invalid token" None.
def test_decode_token_returns_none_instead_of_raising_when_secret_missing():
    token = issue_token(patient_id=1)
    with patch.dict(os.environ, {}, clear=False):
        del os.environ["JWT_SECRET"]
        assert decode_token(token) is None
