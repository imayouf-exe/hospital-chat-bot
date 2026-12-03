import os
os.environ.setdefault("JWT_SECRET", "test-secret-not-for-prod-padded-to-32-bytes")
os.environ.setdefault("DB_ENCRYPTION_KEY", "s6Td1gUzUjZLZUh5ZxDX_h6vCgkCxDspb2lYm-8PW3A=")

import pytest


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """api/app.py's rate limiter (_rate_attempts) is a module-level dict shared
    across the whole pytest process, not per-test state. Without resetting it,
    register/login/chat/lookup calls accumulate across every test file in the
    same run and can trip the limiter for tests that never meant to exercise
    it (discovered when adding tests/test_api_history.py's retroactive-session
    tests pushed test_api_auth.py's register/login calls over the 10/60s
    budget in a combined run, despite both files passing in isolation)."""
    from api.app import _rate_attempts
    _rate_attempts.clear()
    yield
    _rate_attempts.clear()
