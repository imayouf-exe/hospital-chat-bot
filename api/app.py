"""Flask API for the Arabic healthcare chatbot.

Running the server:
  - Dev:        python3 -m api.app
  - Production: gunicorn --workers 1 --threads 4 api.wsgi:app
                (api/wsgi.py, not api.app:app directly — see its module
                docstring for why; and --workers 1 specifically, not more —
                see _check_worker_concurrency_safety() below for why)

Both entrypoints start the same background scheduler (start_background_jobs()
below); plain `import api.app`, which every test file does, never does.

Route handlers live in api/auth_routes.py, api/chat_routes.py,
api/staff_routes.py, and api/directory_routes.py (registered below as
blueprints) — this module is the app factory: Flask app creation, startup
safety checks, the global after_request hook, and the background-job
scheduler. api/helpers.py holds the auth decorators and rate limiter shared
across those blueprints.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'), override=True)

from flask import Flask
from flask_cors import CORS

from api.helpers import _rate_attempts  # noqa: F401 — re-exported: tests/conftest.py imports this directly

app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(__file__), '..', 'ui'),
    static_url_path='',
)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
CORS(app)


def _check_worker_concurrency_safety() -> None:
    """Refuse to start under more than one OS worker process.

    This app's per-session lock (chatbot/pipeline.py's `_session_locks`/
    `_get_session_lock()`) and its in-process rate limiter
    (api/helpers.py's `_rate_attempts` just above) are both plain in-process
    Python objects — safe within one process (any number of threads), but
    silently meaningless across processes. A second gunicorn worker
    (`gunicorn -w 2` or higher) has its own independent, empty copy of both:
    the per-session lock stops preventing the exact TOCTOU races it was
    built to close (two requests for the same session_id landing on two
    different workers each see an uncontended lock), and the rate limiter's
    ceiling silently multiplies by the worker count (10 req/60s per worker
    becomes a de facto 40 req/60s across 4 workers) — both failure modes are
    silent, no crash, no log line. See INFRA_READINESS_RESEARCH_2026-10-20.md
    Finding 3.

    WEB_CONCURRENCY is gunicorn's own recognized env var for worker count
    (https://docs.gunicorn.org/en/stable/settings.html#workers) — checked
    specifically rather than parsing argv, since this must work regardless
    of how gunicorn itself was invoked.

    Use `gunicorn --workers 1 --threads N ...` instead (threads, not worker
    processes) — a threaded single process is exactly the concurrency model
    this app already assumes and was built/hardened for.
    """
    raw = os.environ.get("WEB_CONCURRENCY")
    if not raw:
        return
    try:
        workers = int(raw)
    except ValueError:
        # Not a plain integer — not our place to guess what it means, and
        # test collection / unrelated tooling must never be broken by this.
        return
    if workers > 1:
        raise RuntimeError(
            f"WEB_CONCURRENCY={workers} requests {workers} worker PROCESSES, "
            "but this app's per-session lock (chatbot/pipeline.py) and "
            "in-process rate limiter (api/helpers.py's _rate_attempts) are both "
            "single-process-only safety mechanisms — a second worker process "
            "gets its own independent copy of each, silently reopening "
            "concurrency races and silently loosening rate limits, with no "
            "crash or warning otherwise. Use `gunicorn --workers 1 "
            "--threads N ...` instead (threads, not worker processes) — see "
            "INFRA_READINESS_RESEARCH_2026-10-20.md Finding 3."
        )


_check_worker_concurrency_safety()


@app.after_request
def _disable_caching(response):
    # This project is under active development — a browser reusing a stale
    # cached copy of the UI (even after a "hard refresh", which some
    # browsers honor inconsistently) has repeatedly looked like a live bug.
    # no-store is unambiguous: never cache, never reuse, always refetch.
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response


from api.auth_routes import auth_bp
from api.chat_routes import chat_bp
from api.staff_routes import staff_bp
from api.directory_routes import directory_bp

app.register_blueprint(chat_bp)
app.register_blueprint(auth_bp)
app.register_blueprint(staff_bp)
app.register_blueprint(directory_bp)

# Re-exported for test_api_staff_analytics_ask.py's `patch("api.app.ask_analytics", ...)`-
# style mocks: unittest.mock.patch patches a name in the module where it's
# actually looked up, which since the move to api/staff_routes.py /
# api/chat_routes.py is each route module itself, not here — these imports
# exist only so `api.app.<name>` still resolves for anything that expects it,
# they aren't used by any code in this module.
from chatbot.analytics_copilot import ask_analytics  # noqa: F401
from chatbot.escalation_summary import summarize_escalation  # noqa: F401
from chatbot.redteam import run_red_team  # noqa: F401
from chatbot.voice import transcribe_audio  # noqa: F401
from chatbot.lab_reader import read_lab_image  # noqa: F401


_scheduler_started = False


def start_background_jobs() -> None:
    """Start the APScheduler background jobs (hourly stale flow_state reaper,
    15-minute follow-up-notification scan) exactly once per process.

    Idempotent (same guard-flag pattern as chatbot/db.py's `_migrated_*`
    migration flags) — safe to call more than once, a second call is a no-op.

    IMPORTANT: this must be called explicitly by whichever entrypoint is
    actually going to serve traffic — `python3 -m api.app`'s own __main__
    block below, or api/wsgi.py for a production WSGI server (gunicorn).
    Plain `import api.app` (what every test file does, dozens of times
    across the suite) must NEVER call this on its own — that would leak a
    live background thread into test collection. See
    INFRA_READINESS_RESEARCH_2026-10-20.md Finding 1 for the full reasoning
    on why this used to be a bare `if __name__ == "__main__":` block and why
    that silently broke under any production WSGI server.
    """
    global _scheduler_started
    if _scheduler_started:
        return

    from apscheduler.schedulers.background import BackgroundScheduler
    from chatbot.followup import scan_and_create_notifications
    from chatbot.db import reap_stale_flow_state
    from api.helpers import reap_stale_rate_attempts

    scheduler = BackgroundScheduler(daemon=True)
    scheduler.add_job(scan_and_create_notifications, "interval", minutes=15, id="followup_scan")
    # Found live (2026-10-20, round-2 Category 2 concurrency investigation):
    # this reap used to piggyback on flow_state table creation, gated by a
    # process-global flag that made it fire exactly once per process
    # lifetime instead of recurring — see chatbot/db.py:reap_stale_flow_state()'s
    # own docstring. Moved to the same scheduled-job pattern as the
    # follow-up scan above, hourly, independent of connection lifecycle.
    scheduler.add_job(reap_stale_flow_state, "interval", minutes=60, id="flow_state_reap")
    # Found live (2026-10-22 security audit, finding M4): api/helpers.py's
    # _rate_attempts dict never shrinks on its own -- same hourly-sweep
    # pattern as the flow_state reap above.
    scheduler.add_job(reap_stale_rate_attempts, "interval", minutes=60, id="rate_attempts_reap")
    scheduler.start()
    _scheduler_started = True


if __name__ == "__main__":
    start_background_jobs()
    app.run(host="0.0.0.0", port=5000, threaded=True)
