import os
import time

import jwt
from werkzeug.security import check_password_hash, generate_password_hash

JWT_ALGO = "HS256"
JWT_TTL_SECONDS = 7 * 24 * 3600  # 7 days — demo scope, no refresh-token rotation


def _secret() -> str:
    secret = os.environ.get("JWT_SECRET")
    if not secret:
        raise RuntimeError("JWT_SECRET is not set — see .env")
    return secret


def hash_password(password: str) -> str:
    return generate_password_hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return check_password_hash(password_hash, password)


def issue_token(patient_id: int) -> str:
    payload = {"patient_id": patient_id, "type": "patient", "exp": int(time.time()) + JWT_TTL_SECONDS}
    return jwt.encode(payload, _secret(), algorithm=JWT_ALGO)


def issue_staff_token(employee_id: int, username: str) -> str:
    """Same secret/algorithm as issue_token(), but the 'type' claim keeps
    staff and patient tokens from being interchangeable — a patient token
    lacks 'employee_id'/type='staff', and vice versa, so neither decorator
    accepts the other's token even though both are just HS256 JWTs signed
    with the one shared JWT_SECRET."""
    payload = {
        "employee_id": employee_id,
        "username": username,
        "type": "staff",
        "exp": int(time.time()) + JWT_TTL_SECONDS,
    }
    return jwt.encode(payload, _secret(), algorithm=JWT_ALGO)


def decode_token(token: str) -> dict | None:
    # Found live (2026-10-16, 6-agent QA sweep, agent 3): _secret() raises a
    # bare RuntimeError (not a jwt.PyJWTError) when JWT_SECRET is missing —
    # the exact failure mode behind the earlier JWT_SECRET incident this
    # session — so every call site decoding a token got an unhandled 500
    # instead of this function's normal "invalid token" None.
    try:
        return jwt.decode(token, _secret(), algorithms=[JWT_ALGO])
    except (jwt.PyJWTError, RuntimeError):
        return None
