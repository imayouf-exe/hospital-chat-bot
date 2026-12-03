"""Production WSGI entrypoint.

Run with:
    gunicorn --workers 1 --threads 4 api.wsgi:app

Why this module exists instead of pointing gunicorn straight at `api.app:app`:
gunicorn's standard invocation only ever *imports* the target module — it
never runs it as `__main__`. `api/app.py`'s own `if __name__ == "__main__":`
block (used by `python3 -m api.app`, the dev-server entrypoint) is exactly
where the background scheduler (hourly stale flow_state reaper, 15-minute
follow-up-notification scan — see `api.app.start_background_jobs()`) gets
started, and that block deliberately never runs on a plain import — every
test file does `from api.app import app` / `import api.app`, and a
background thread must never leak into test collection.

This module closes that gap for a real production server: it imports the
real Flask `app` object unchanged, then explicitly calls the same
`start_background_jobs()` function at *module* level (not gated on
`__main__`) — so `gunicorn api.wsgi:app` starts the scheduler, while
`import api.app` alone (tests) still never does.

`start_background_jobs()` is idempotent (safe no-op if already started), so
there's no danger from gunicorn's `--preload` re-importing this module, or
from anything else calling it twice.

Only ever run this with `--workers 1` (`--threads N` for concurrency
instead) — see `api/app.py`'s `_check_worker_concurrency_safety()` for why
more than one worker *process* silently breaks this app's per-session lock
and rate limiter. `_check_worker_concurrency_safety()` runs at import time
(inside `api.app`) regardless of which entrypoint is used, so a
misconfigured `WEB_CONCURRENCY` > 1 fails loudly here too.

See INFRA_READINESS_RESEARCH_2026-10-20.md Finding 1 for the full background.
"""
from api.app import app, start_background_jobs

start_background_jobs()

__all__ = ["app"]
