"""Regression guard for api/app.py's background-scheduler startup wiring.

Context (see INFRA_READINESS_RESEARCH_2026-10-20.md Finding 1): the hourly
stale-flow-state reaper and 15-minute follow-up scan used to be started only
inside `if __name__ == "__main__":`, specifically so a plain `import api.app`
(what every other test file in this suite does) never spun up a background
thread during test collection. That was correct for tests, but it also meant
a real production WSGI server (`gunicorn api.app:app`, which only ever
*imports* the module) silently never started either job.

The fix: `api.app.start_background_jobs()` is a standalone, idempotent
function, called explicitly by `python3 -m api.app`'s __main__ block and by
the new `api/wsgi.py` production entrypoint — but never by a plain import.

These tests verify the actual observed behavior of each entrypoint in a
fresh subprocess (not just by reading the code), since the whole point is
making sure a background thread does or doesn't actually exist.
"""
import os
import subprocess
import sys

_ROOT = os.path.join(os.path.dirname(__file__), "..")

_CHECK_NOT_STARTED = """
import api.app as app_module

# Importing the module alone must never start the scheduler.
assert app_module._scheduler_started is False, (
    "plain `import api.app` must never start the background scheduler "
    "(this is what every test file in the suite does)"
)
print("OK: scheduler not started on plain import")
"""

_CHECK_STARTED_VIA_WSGI = """
import api.wsgi as wsgi_module

# Importing the production WSGI entrypoint must start the scheduler.
assert wsgi_module.app is not None
from api import app as app_module
assert app_module._scheduler_started is True, (
    "importing api.wsgi must start the background scheduler — this is the "
    "module gunicorn is meant to load (`gunicorn api.wsgi:app`)"
)

# Confirm via APScheduler's own reported state, not just our own flag.
# Walk gc to find the actual BackgroundScheduler instance started inside
# start_background_jobs() (it's a local variable there, not exposed as a
# module attribute) and confirm it is really running with both jobs.
import gc
import apscheduler.schedulers.background as bg
schedulers = [o for o in gc.get_objects() if isinstance(o, bg.BackgroundScheduler)]
assert len(schedulers) >= 1, "no BackgroundScheduler instance found at all"
sched = schedulers[0]
assert sched.running is True, "BackgroundScheduler exists but is not running"
job_ids = {job.id for job in sched.get_jobs()}
assert job_ids == {"followup_scan", "flow_state_reap", "rate_attempts_reap"}, job_ids
print("OK: scheduler started and running via api.wsgi, jobs:", job_ids)
"""

_CHECK_MAIN_MODULE_STARTS_IT = """
import api.app as app_module

assert app_module._scheduler_started is False
app_module.start_background_jobs()
assert app_module._scheduler_started is True

import gc
import apscheduler.schedulers.background as bg
schedulers = [o for o in gc.get_objects() if isinstance(o, bg.BackgroundScheduler)]
assert len(schedulers) >= 1
assert schedulers[0].running is True
print("OK: start_background_jobs() (what the __main__ block calls) starts it")
"""

_CHECK_IDEMPOTENT = """
import api.app as app_module
import gc
import apscheduler.schedulers.background as bg

app_module.start_background_jobs()
app_module.start_background_jobs()  # must be a safe no-op the second time
app_module.start_background_jobs()

schedulers = [o for o in gc.get_objects() if isinstance(o, bg.BackgroundScheduler)]
assert len(schedulers) == 1, (
    f"start_background_jobs() must be idempotent, found {len(schedulers)} schedulers"
)
print("OK: start_background_jobs() is idempotent")
"""


def _run(snippet: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_plain_import_does_not_start_scheduler():
    """`import api.app` (what every test file does) must never start the
    background scheduler — the non-negotiable constraint this whole fix is
    built around."""
    result = _run(_CHECK_NOT_STARTED)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK: scheduler not started on plain import" in result.stdout


def test_wsgi_entrypoint_starts_scheduler():
    """`import api.wsgi` (what `gunicorn api.wsgi:app` does) must start the
    scheduler, confirmed via APScheduler's own `.running` state and job
    list, not just our own bookkeeping flag."""
    result = _run(_CHECK_STARTED_VIA_WSGI)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK: scheduler started and running via api.wsgi" in result.stdout


def test_main_module_start_background_jobs_still_works():
    """`python3 -m api.app`'s __main__ block calls start_background_jobs()
    directly — confirm that path still actually starts a running scheduler
    (no behavior change for the existing dev workflow)."""
    result = _run(_CHECK_MAIN_MODULE_STARTS_IT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK: start_background_jobs() (what the __main__ block calls) starts it" in result.stdout


def test_start_background_jobs_is_idempotent():
    """Calling start_background_jobs() more than once must not start a
    second scheduler (same idempotent-guard pattern as chatbot/db.py's
    migration flags)."""
    result = _run(_CHECK_IDEMPOTENT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK: start_background_jobs() is idempotent" in result.stdout
