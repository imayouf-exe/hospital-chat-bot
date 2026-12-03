"""Shared auth decorators, rate limiting, and feedback-table helpers used
across api/*_routes.py blueprints. Factored out of api/app.py so every
blueprint can depend on one copy instead of each re-deriving its own.
"""
import time
import sqlite3
from functools import wraps

from flask import request, jsonify, g

from chatbot.db import get_db
from chatbot.auth import decode_token
from chatbot.disambiguation_flow import _INTENT_LABELS as _TRAINED_INTENTS


# ── Rate limiting ─────────────────────────────────────────────────────────────
_rate_attempts: dict[str, list[float]] = {}


def _rate_limited(key: str, limit: int = 20, window: int = 60) -> bool:
    now = time.time()
    hits = [t for t in _rate_attempts.get(key, []) if now - t < window]
    if len(hits) >= limit:
        _rate_attempts[key] = hits
        return True
    hits.append(now)
    _rate_attempts[key] = hits
    return False


def reap_stale_rate_attempts(max_idle_seconds: int = 3600) -> int:
    """`_rate_attempts` only ever prunes a key's own list when that exact key
    is checked again (see `_rate_limited` above) -- an abandoned key (a
    one-off IP, a session_id never reused) lingers in the dict for the rest
    of the process lifetime, a slow unbounded-memory-growth DoS. Run
    periodically (see api/app.py:start_background_jobs(), same hourly-job
    pattern as chatbot/db.py:reap_stale_flow_state()) rather than gating on
    every lookup, which would add overhead to the hot rate-limiting path for
    no real benefit. 3600s default comfortably exceeds every window currently
    passed to _rate_limited() (all 60s)."""
    now = time.time()
    stale = [k for k, hits in _rate_attempts.items() if not hits or now - max(hits) > max_idle_seconds]
    for k in stale:
        del _rate_attempts[k]
    return len(stale)


# ── /feedback input validation ──────────────────────────────────────────────
# Found live (2026-10-22 security audit, finding H1): /feedback is fully
# unauthenticated and stored meta.tier/intent/confidence with zero
# validation -- a planted bad value here is what made the staff-dashboard
# stored-XSS chain (finding C1, fixed in ui/staff_dashboard.html) possible in
# the first place. Validating here closes the root cause, not just the
# rendering symptom.
#
# The valid intent set is NOT just the 21 trained AraBERT intents
# (chatbot/disambiguation_flow.py's _INTENT_LABELS, reused here as the single
# source of truth rather than a second drifting list) -- chatbot/pipeline.py
# also legitimately returns "medication_refill" and "symptom_triage" for
# Tier-0-only flows that were never trained as AraBERT intents, and None for
# Tier-1 FAQ hits (see pipeline.py's "intent": ... literals).
_VALID_FEEDBACK_INTENTS = frozenset(_TRAINED_INTENTS.keys()) | {"medication_refill", "symptom_triage"}
_VALID_FEEDBACK_TIERS = frozenset({0, 1, 2, 3})


def _validate_feedback_meta(meta: dict) -> dict:
    """Returns a dict with tier/intent/confidence sanitized -- anything
    outside the known-legitimate shape becomes None rather than being
    rejected outright, since /feedback's auto-log call is fire-and-forget
    from the frontend and shouldn't 400 over a logging field."""
    tier = meta.get("tier")
    try:
        tier = int(tier)
    except (TypeError, ValueError):
        tier = None
    if tier not in _VALID_FEEDBACK_TIERS:
        tier = None

    intent = meta.get("intent")
    if intent not in _VALID_FEEDBACK_INTENTS:
        intent = None

    confidence = meta.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not (0.0 <= confidence <= 1.0):
        confidence = None

    return {"tier": tier, "intent": intent, "confidence": confidence}


# ── CSV export sanitization ─────────────────────────────────────────────────
def _csv_sanitize(value):
    """Neutralizes CSV/formula injection (CWE-1236): a cell value starting
    with =, +, -, @, or a leading tab/CR is interpreted as a formula by
    Excel/Sheets when the exported file is later opened there. Prefixing
    with a literal quote forces spreadsheet software to treat it as plain
    text. Found live (2026-10-22 security audit, finding H2) in
    /staff/annotations/export's CSV branch, where the exported value is raw
    decrypted patient message text."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


# ── Patient authentication ──────────────────────────────────────────────────
# Real login, additive to the existing phone-only chat flows (booking_flow.py,
# refill_flow.py) — those still work unauthenticated by design, since they're
# reached from an anonymous chat session. This gives patients who register a
# genuine identity instead of "knows a phone number", starting with a first
# authenticated surface (/auth/me/bookings). Migrating the chat-based flows
# themselves to require auth is a larger follow-up, not done here.
def require_auth(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        header = request.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return jsonify({"error": "Unauthorized"}), 401
        payload = decode_token(header[len("Bearer "):])
        if not payload or payload.get("type") != "patient":
            return jsonify({"error": "Unauthorized"}), 401
        # Found live (2026-10-16, 6-agent QA sweep, agent 3): a deleted
        # account's token (stateless JWT, no server-side revocation list)
        # stayed valid for its full 7-day life — contradicting the delete
        # endpoint's own "access removed" copy. auth_me_delete() already
        # clears Password_Hash as its deletion signal; reusing that same
        # check here revokes every outstanding token for that patient_id
        # immediately, with no new revocation-table infrastructure needed.
        row = get_db().execute(
            "SELECT Password_Hash FROM patient WHERE Patient_ID = ?", (payload["patient_id"],)
        ).fetchone()
        if not row or not row["Password_Hash"]:
            return jsonify({"error": "Unauthorized"}), 401
        g.patient_id = payload["patient_id"]
        return f(*args, **kwargs)
    return wrapper


def _optional_patient_id() -> int | None:
    """Like require_auth's token check, but non-fatal — /feedback is called
    from both anonymous and logged-in chat sessions, so a missing or invalid
    token just means the turn logs without a patient_id, not a 401."""
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return None
    payload = decode_token(header[len("Bearer "):])
    if not payload or payload.get("type") != "patient":
        return None
    return payload.get("patient_id")


# Found live (2026-10-20, round-2 Category 2 concurrency/identity
# investigation): the claim below used a client-supplied session_id with
# no proof of ownership at all -- anyone who ever learned another user's
# session_id (not guessable, a real UUIDv4, but leaks by ordinary means: a
# log line, a shared screen, a URL) could retroactively claim their
# anonymous chat history, including real symptom descriptions, at any
# later time. Confirmed via code read; presented to the user with 4 fix
# options; time-window restriction chosen. A legitimate "I was anonymous,
# just now logging in" flow is always immediate -- requiring the session
# to show chat activity within the last half hour closes the realistic
# "a session_id leaked into a log/screenshot long ago, exploited much
# later" attack path. Does NOT close an attacker who acts within the same
# window right after intercepting a live session -- a genuinely different,
# harder problem (see CONCURRENCY_FINDINGS_2026-10-20.md's other 3
# options), accepted as this fix's scope per the user's explicit choice.
_CLAIM_WINDOW_MINUTES = 30


def _claim_anonymous_session(db, patient_id: int, session_id: str) -> None:
    """Links any chat_feedback turns already logged under this browser
    session (before the patient logged in) to their new/returning account,
    so their history doesn't silently start mid-conversation. Gated on
    recent activity -- see _CLAIM_WINDOW_MINUTES above."""
    if not session_id:
        return
    _ensure_feedback_table()
    recent_activity = db.execute(
        "SELECT 1 FROM chat_feedback WHERE session_id = ? AND patient_id IS NULL "
        "AND created_at >= datetime('now', ?) LIMIT 1",
        (session_id, f'-{_CLAIM_WINDOW_MINUTES} minutes'),
    ).fetchone()
    if not recent_activity:
        return
    db.execute(
        "UPDATE chat_feedback SET patient_id = ? WHERE session_id = ? AND patient_id IS NULL",
        (patient_id, session_id),
    )
    db.commit()


# ── Feedback table (created on first use, no re-seed needed) ──────────────────
_FEEDBACK_RETENTION_DAYS = 90
_feedback_retention_purged = False


def _ensure_feedback_table():
    global _feedback_retention_purged
    get_db().execute("""
        CREATE TABLE IF NOT EXISTS chat_feedback (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT,
            user_message TEXT NOT NULL,
            bot_reply   TEXT NOT NULL,
            tier        TEXT,
            intent      TEXT,
            confidence  REAL,
            sources     TEXT,
            feedback    TEXT,
            note        TEXT,
            patient_id  INTEGER,
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    try:
        get_db().execute("ALTER TABLE chat_feedback ADD COLUMN patient_id INTEGER")
    except sqlite3.OperationalError:
        pass
    if not _feedback_retention_purged:
        # Data-minimization retention policy (PDPL: don't keep personal data
        # longer than the purpose requires) - opportunistic reap once per
        # process, same lightweight pattern as flow_state's purge in db.py
        # rather than a background scheduler, which is enough at demo scale.
        get_db().execute(
            "DELETE FROM chat_feedback WHERE created_at < datetime('now', ?)",
            (f"-{_FEEDBACK_RETENTION_DAYS} days",),
        )
        _feedback_retention_purged = True
    get_db().commit()


# ── Staff authentication ─────────────────────────────────────────────────────
# Per-staff accounts (PLAN_2026-09-22.md item 4), replacing the single shared
# STAFF_KEY — every holder of that key was indistinguishable from any other,
# so nothing could ever say *who* viewed a patient's ticket or changed a
# doctor's schedule. Credentials live on the existing employee table
# (Username/Password_Hash, added via chatbot/db.py's idempotent migration,
# same pattern as patient auth) rather than a new table — staff already are
# rows in that table. No public self-register endpoint: accounts are
# provisioned out-of-band (seeded, or set directly), not self-claimed by
# guessing a small, easily-enumerable Employee_ID the way a public claim
# endpoint would allow.
def require_staff_auth(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        header = request.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return jsonify({"error": "Unauthorized"}), 401
        payload = decode_token(header[len("Bearer "):])
        if not payload or payload.get("type") != "staff":
            return jsonify({"error": "Unauthorized"}), 401
        # Found live (2026-10-20, account/auth testing pass): require_auth
        # (patient side) already re-checks Password_Hash on every request,
        # fixed 2026-10-16 after a deleted patient account's stateless JWT
        # stayed valid for its full 7-day life — this decorator never got
        # the same fix. A staff account has no public revocation endpoint
        # (same as it has no public self-register one — provisioning is
        # explicitly out-of-band), but an admin manually nulling
        # Password_Hash out-of-band (e.g. an employee leaving) must revoke
        # already-issued tokens immediately too, the same guarantee
        # patients already have, especially since staff tokens reach
        # ticket/patient-record/triage-log data.
        row = get_db().execute(
            "SELECT Password_Hash FROM employee WHERE Employee_ID = ?", (payload["employee_id"],)
        ).fetchone()
        if not row or not row["Password_Hash"]:
            return jsonify({"error": "Unauthorized"}), 401
        g.employee_id = payload["employee_id"]
        g.staff_username = payload.get("username", "")
        return f(*args, **kwargs)
    return wrapper


def _audit(action: str, resource_id=None) -> None:
    db = get_db()
    db.execute(
        "INSERT INTO staff_audit_log (employee_id, username, action, resource_id) VALUES (?, ?, ?, ?)",
        (g.employee_id, g.staff_username, action, None if resource_id is None else str(resource_id)),
    )
    db.commit()
