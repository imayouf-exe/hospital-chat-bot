"""Regression guard for api/app.py's multi-worker-process startup check.

Context (see INFRA_READINESS_RESEARCH_2026-10-20.md Finding 3): this app's
per-session lock (chatbot/pipeline.py's `_session_locks`) and in-process rate
limiter (api/app.py's `_rate_attempts`) are both plain Python objects, safe
within one process but silently meaningless across multiple OS worker
processes (e.g. `gunicorn -w 4`) — no crash, no warning, just quietly
reopened concurrency races and a quietly loosened rate limit.

`api.app._check_worker_concurrency_safety()` turns that silent failure mode
into a loud one: it raises RuntimeError at import/startup time if
WEB_CONCURRENCY (gunicorn's own recognized env var for worker count) is set
to an integer greater than 1.

These tests run the check in a fresh subprocess (rather than monkeypatching
os.environ in-process) because the guard runs once, at module import time —
the only realistic way to re-exercise it per-scenario is a fresh interpreter,
which also happens to prove it fires at real import time, not just when
manually invoked.
"""
import os
import subprocess
import sys

_ROOT = os.path.join(os.path.dirname(__file__), "..")


def _import_with_env(web_concurrency):
    env = dict(os.environ)
    if web_concurrency is None:
        env.pop("WEB_CONCURRENCY", None)
    else:
        env["WEB_CONCURRENCY"] = web_concurrency
    return subprocess.run(
        [sys.executable, "-c", "import api.app; print('IMPORT_OK')"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )


def test_web_concurrency_greater_than_one_raises():
    result = _import_with_env("4")
    assert result.returncode != 0, result.stdout + result.stderr
    assert "RuntimeError" in result.stderr
    assert "WEB_CONCURRENCY=4" in result.stderr
    assert "per-session lock" in result.stderr
    assert "rate limiter" in result.stderr


def test_web_concurrency_two_raises():
    result = _import_with_env("2")
    assert result.returncode != 0, result.stdout + result.stderr
    assert "RuntimeError" in result.stderr


def test_web_concurrency_one_does_not_raise():
    result = _import_with_env("1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "IMPORT_OK" in result.stdout


def test_web_concurrency_unset_does_not_raise():
    """The common case — this is what every test in the suite relies on."""
    result = _import_with_env(None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "IMPORT_OK" in result.stdout


def test_web_concurrency_non_integer_does_not_raise():
    """A malformed value shouldn't crash import — not this guard's job to
    validate the shape of an unrelated env var, only to catch a clearly
    excessive worker count."""
    result = _import_with_env("not-a-number")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "IMPORT_OK" in result.stdout
