import os
import re
import sqlite3
import threading
from difflib import SequenceMatcher

from werkzeug.security import generate_password_hash

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'hospital.db')

_local = threading.local()

# Arabic diacritics / tashkeel (harakat, shadda, sukun, etc.)
_DIACRITICS = re.compile(r'[ً-ٟؐ-ؚۖ-ۜ۟-۪ۤۧۨ-ۭ]')


def strip_diacritics(text: str) -> str:
    """Public wrapper so callers outside this module (chatbot/pipeline.py)
    can normalize input the same way search_faq_ranked() always has —
    previously only Tier 1 (FAQ search) stripped diacritics before matching;
    Tier 0's regex and Tier 2's classifier saw raw text, so a heavily
    vocalized emergency phrase could silently misroute (found live via the
    red-team scan, PLAN_PHASE4_FINAL.md, 2026-09-22)."""
    return _DIACRITICS.sub('', text)


_EASTERN_ARABIC_DIGITS = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')


def normalize_phone(text: str) -> str:
    """Canonical local-format phone string ('05XXXXXXXX') from whatever a
    patient actually typed, for both storage and lookup. Found live
    (2026-10-15, adversarial/data-integrity subagent reviews):
    - Eastern Arabic-Indic digits (٠-٩) aren't automatically Western digits
      to Python's `\\D`/`\\D` — every call site that did a bare
      `re.sub(r'\\D', '', text)` passed Arabic-Indic digits through
      UNCONVERTED, so a phone typed in Eastern digits at booking time and
      the identical real number typed in Western digits at lookup/cancel
      time produced two different stored/queried strings.
    - '+9665XXXXXXXX'/'9665XXXXXXXX' (international) and '05XXXXXXXX'
      (local) are the same real number but, again, two different strings
      after a bare digit-strip — booking with one and looking up with the
      other silently found nothing.
    Both are folded into one canonical local-format string here, used by
    every phone-collecting step in booking_flow.py/refill_flow.py/app.py
    instead of each doing its own ad hoc re.sub(r'\\D', ...)."""
    digits = re.sub(r'\D', '', text.translate(_EASTERN_ARABIC_DIGITS))
    if digits.startswith('966') and len(digits) == 12:
        digits = '0' + digits[3:]
    elif digits.startswith('00966') and len(digits) == 14:
        digits = '0' + digits[5:]
    return digits


_SAUDI_MOBILE_RE = re.compile(r'^0?5\d{8}$')


def is_valid_saudi_mobile(phone: str) -> bool:
    """True for a normalize_phone() output actually shaped like a real
    Saudi mobile number — '5XXXXXXXX' (9 digits, leading zero omitted) or
    '05XXXXXXXX' (10 digits). Found live (2026-10-19): every phone-
    collecting step across booking_flow.py/refill_flow.py/app.py only
    checked digit COUNT (9-10), never shape — '123456789' (9 digits, no
    '5' prefix at all, not a real number) passed straight through, got
    stored as a confirmed booking's contact number, and the response
    promised reception would call it back even though there was no real
    number to call. Centralized here, same reasoning as normalize_phone's
    own docstring: one shared check instead of each call site re-deriving
    its own ad hoc length bound."""
    return bool(_SAUDI_MOBILE_RE.match(phone))


# Purely functional words — excluded from content-overlap to reduce noise
_STOP_WORDS = frozenset({
    'في', 'من', 'على', 'عله', 'إلى', 'الى', 'اله', 'هل', 'ما', 'كيف',
    'لماذا', 'متى', 'امتى', 'اين', 'وين', 'عند', 'عنده', 'مع',
    'هذا', 'هذه', 'هاذا', 'هاذه', 'ذلك', 'التي', 'الذي', 'اللي',
    'او', 'و', 'ثم', 'لكن', 'بس', 'لو', 'لان', 'لانه', 'حتى',
    'قد', 'ان', 'إن', 'لا', 'ليس', 'هناك', 'هنا', 'فيه', 'فيها',
    'عن', 'بعد', 'قبل', 'بين', 'عبر', 'خلال', 'حول', 'اثناء',
    'انا', 'نحن', 'هو', 'هي', 'هم', 'انتم', 'انت',
    'يمكن', 'ممكن', 'اقدر', 'تقدر', 'ارجو', 'الرجاء',
})


_DOCTOR_NAMES_EN = {
    1: 'Dr. Ahmed Al-Shammari', 2: 'Dr. Sarah Al-Qahtani', 3: 'Dr. Mohammed Al-Amri',
    4: 'Dr. Noura Al-Harithi', 5: 'Dr. Khalid Al-Salem', 6: 'Dr. Fatima Al-Dosari',
    7: 'Dr. Abdullah Al-Mutairi', 8: 'Dr. Reem Al-Otaibi', 9: 'Dr. Yousef Al-Ghamdi',
    10: 'Dr. Mona Al-Zahrani', 11: 'Dr. Turki Al-Rashidi', 12: 'Dr. Hind Al-Malki',
}

_migrated_doctor_en = False


def _ensure_doctor_english_names(conn: sqlite3.Connection) -> None:
    """One-time idempotent migration for DBs created before Doctor_Name_EN
    existed — avoids requiring a destructive data/seed_db.py reset."""
    global _migrated_doctor_en
    if _migrated_doctor_en:
        return
    try:
        conn.execute("ALTER TABLE doctor ADD COLUMN Doctor_Name_EN TEXT")
    except sqlite3.OperationalError:
        pass
    conn.executemany(
        "UPDATE doctor SET Doctor_Name_EN = ? WHERE Doctor_ID = ?",
        [(name, doc_id) for doc_id, name in _DOCTOR_NAMES_EN.items()],
    )
    conn.commit()
    _migrated_doctor_en = True


_migrated_doctor_active = False


def _ensure_doctor_active_column(conn: sqlite3.Connection) -> None:
    """One-time idempotent migration for the admin-panel doctor CRUD's
    soft-delete: chatbot_booking.doctor_id references existing bookings, so
    a real DELETE would either orphan those rows or need a destructive
    cascade. Is_Active defaults to 1 (existing rows stay visible); a
    'deleted' doctor just flips to 0 and is filtered out of every
    patient-facing listing below, while their booking history is untouched."""
    global _migrated_doctor_active
    if _migrated_doctor_active:
        return
    try:
        conn.execute("ALTER TABLE doctor ADD COLUMN Is_Active INTEGER DEFAULT 1")
    except sqlite3.OperationalError:
        pass
    conn.execute("UPDATE doctor SET Is_Active = 1 WHERE Is_Active IS NULL")
    conn.commit()
    _migrated_doctor_active = True


_migrated_patient_auth = False


def _ensure_patient_auth_column(conn: sqlite3.Connection) -> None:
    """One-time idempotent migration adding password auth to existing patient
    rows — same ALTER TABLE + guard-flag pattern as Doctor_Name_EN, no
    destructive reset needed."""
    global _migrated_patient_auth
    if _migrated_patient_auth:
        return
    try:
        conn.execute("ALTER TABLE patient ADD COLUMN Password_Hash TEXT")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    _migrated_patient_auth = True


_migrated_chatbot_booking = False


def _ensure_chatbot_booking_table(conn: sqlite3.Connection) -> None:
    """Moved here from booking_flow.py:_ensure_table() — that version only
    ran the first time a booking was actually created, so any code reading
    chatbot_booking before one existed (api/app.py's /booking/lookup and
    /auth/me/bookings) hit 'no such table' on a genuinely fresh DB. Running
    it from get_db() guarantees the table exists no matter which code path
    touches it first."""
    global _migrated_chatbot_booking
    if _migrated_chatbot_booking:
        return
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chatbot_booking (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name   TEXT,
            patient_phone  TEXT,
            doctor_id      INTEGER,
            doctor_name    TEXT,
            specialty      TEXT,
            preferred_date TEXT,
            preferred_day  TEXT,
            preferred_time TEXT,
            status         TEXT DEFAULT 'معلق',
            created_at     TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    try:
        conn.execute("ALTER TABLE chatbot_booking ADD COLUMN preferred_time TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        conn.execute("ALTER TABLE chatbot_booking ADD COLUMN booking_code TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        # PLAN_2026-09-22.md item 6, soft-link approach: when the chat
        # session making this booking was authenticated, record which
        # patient account it belongs to alongside the phone number already
        # collected — anonymous bookings still work unchanged (NULL here).
        conn.execute("ALTER TABLE chatbot_booking ADD COLUMN patient_id INTEGER")
    except sqlite3.OperationalError:
        pass
    try:
        # PLAN_PHASE4_FINAL.md's no-show risk classifier (2026-09-22) —
        # staff-recorded real outcome (NULL until known, 0 = attended,
        # 1 = no-show). Doubles as the eventual source of real training
        # data; chatbot/no_show_model.py trains on synthetic data only
        # until enough real-labeled rows exist.
        conn.execute("ALTER TABLE chatbot_booking ADD COLUMN no_show INTEGER")
    except sqlite3.OperationalError:
        pass
    try:
        # Found live (2026-10-15, Playwright double-booking probe):
        # idx_booking_slot below used to constrain on the raw typed
        # preferred_time string -- "10 صباحا", "10:00 ص", and the
        # Arabic-Indic "١٠:٠٠ ص" all mean the identical real clock time but
        # are three different strings, so all three could independently
        # book the same doctor/date/time. preferred_time_key holds a
        # canonical "HH:MM" (24h) form via booking_flow.py's
        # _canonical_time_key() whenever the time is confidently parseable
        # (falls back to the normalized raw string otherwise, same
        # never-block-what-we-can't-parse philosophy as _time_in_range) --
        # preferred_time itself is untouched and still shown to the patient
        # exactly as they typed it.
        conn.execute("ALTER TABLE chatbot_booking ADD COLUMN preferred_time_key TEXT")
    except sqlite3.OperationalError:
        pass
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_booking_code "
        "ON chatbot_booking(booking_code) WHERE booking_code IS NOT NULL"
    )
    # _check_slot_available() (booking_flow.py) is checked once, at the
    # await_time step — the actual INSERT happens later, after the user
    # types their phone number, leaving a real window for two patients to
    # both land on the same slot. This is the backstop: the insert itself
    # can never succeed twice for one (doctor, date, time).
    #
    # Keyed on preferred_time_key, not preferred_time -- see the ALTER TABLE
    # comment above. idx_booking_slot (old definition, keyed on the raw
    # preferred_time) is dropped first since CREATE INDEX IF NOT EXISTS
    # would otherwise leave an already-existing index under this name on
    # its old column list forever, silently never picking up the fix.
    conn.execute("DROP INDEX IF EXISTS idx_booking_slot")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_booking_slot "
        "ON chatbot_booking(doctor_id, preferred_date, preferred_time_key) "
        "WHERE status != 'ملغي' AND preferred_date IS NOT NULL AND preferred_time_key IS NOT NULL"
    )
    conn.commit()
    _migrated_chatbot_booking = True


_migrated_tickets = False


def _ensure_tickets_table(conn: sqlite3.Connection) -> None:
    """Moved here from tickets.py:_ensure_table() for the same reason
    _ensure_chatbot_booking_table was — that version only ran the first time
    a ticket was actually created, so a fresh DB's first read (e.g.
    api/app.py's new POST /staff/tickets/<id>/summarize hitting an unknown
    id before any ticket ever existed) hit 'no such table'/'no such column'
    instead of the intended 404."""
    global _migrated_tickets
    if _migrated_tickets:
        return
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            patient_phone TEXT,
            intent        TEXT,
            message       TEXT NOT NULL,
            status        TEXT DEFAULT 'مفتوح',
            staff_note    TEXT,
            created_at    TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at    TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    try:
        # PLAN_2026-09-22.md item 6, soft-link approach: same as
        # chatbot_booking.patient_id — set only when the chat session that
        # created this ticket (e.g. a medication_refill request) was
        # authenticated, NULL for anonymous sessions.
        conn.execute("ALTER TABLE tickets ADD COLUMN patient_id INTEGER")
    except sqlite3.OperationalError:
        pass
    try:
        # PLAN_PHASE4_FINAL.md's structured escalation summary (2026-09-22) —
        # generated lazily on staff request (chatbot/escalation_summary.py),
        # never at ticket-creation time, so a Gemini call never adds latency
        # to the patient's own chat turn. JSON text; NULL until generated.
        conn.execute("ALTER TABLE tickets ADD COLUMN ai_summary TEXT")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    _migrated_tickets = True


# Demo login for the two seeded employees a staff dashboard would plausibly
# use post-migration — (Employee_ID, Username, password). Only backfilled
# when Username is still NULL, so a real password change is never silently
# overwritten by a later migration run on the same DB.
_DEMO_STAFF_CREDENTIALS = [
    (1, 'admin', 'Admin@2026'),                # سلطان أحمد الرشيدي، مدير المستشفى
    (2, 'nursing_manager', 'Nursing@2026'),    # نجلاء سعد القحطاني، مدير التمريض
]

_migrated_employee_auth = False


def _ensure_employee_auth_columns(conn: sqlite3.Connection) -> None:
    """One-time idempotent migration adding per-staff login credentials onto
    the existing employee table — replaces the single shared STAFF_KEY (every
    holder indistinguishable from any other) with real, accountable staff
    identities. Same ALTER TABLE + guard-flag pattern as Doctor_Name_EN and
    the patient Password_Hash column above; also mirrors Doctor_Name_EN in
    backfilling its own demo data here rather than in data/seed_db.py, so a
    fresh seed + one Flask request produces working demo staff logins with no
    manual step."""
    global _migrated_employee_auth
    if _migrated_employee_auth:
        return
    try:
        conn.execute("ALTER TABLE employee ADD COLUMN Username TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        conn.execute("ALTER TABLE employee ADD COLUMN Password_Hash TEXT")
    except sqlite3.OperationalError:
        pass
    for employee_id, username, password in _DEMO_STAFF_CREDENTIALS:
        conn.execute(
            "UPDATE employee SET Username = ?, Password_Hash = ? "
            "WHERE Employee_ID = ? AND Username IS NULL",
            (username, generate_password_hash(password), employee_id),
        )
    conn.commit()
    _migrated_employee_auth = True


_migrated_staff_audit = False


def _ensure_staff_audit_table(conn: sqlite3.Connection) -> None:
    """Records which staff account viewed or changed what — the
    accountability the shared STAFF_KEY never had."""
    global _migrated_staff_audit
    if _migrated_staff_audit:
        return
    conn.execute("""
        CREATE TABLE IF NOT EXISTS staff_audit_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id INTEGER NOT NULL,
            username    TEXT NOT NULL,
            action      TEXT NOT NULL,
            resource_id TEXT,
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    _migrated_staff_audit = True


_migrated_triage_log = False


def _ensure_triage_log_table(conn: sqlite3.Connection) -> None:
    """Backing store for chatbot/triage_flow.py's symptom-triage sessions,
    staff-visible per PLAN_PHASE3_SCOPING.md's 'log it' decision (2026-09-22).
    body_area/symptom are encrypted (chatbot/crypto.py) — patient-described
    health content, same precedent as chat_feedback.user_message/bot_reply;
    severity/duration/triage_level/recommended_specialty/red_flag_triggered
    stay plaintext structured metadata so staff analytics can GROUP BY them,
    same precedent as chat_feedback.tier/intent/confidence staying plaintext."""
    global _migrated_triage_log
    if _migrated_triage_log:
        return
    conn.execute("""
        CREATE TABLE IF NOT EXISTS triage_log (
            id                     INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id             TEXT,
            patient_id             INTEGER,
            body_area              TEXT NOT NULL,
            symptom                TEXT NOT NULL,
            severity               TEXT NOT NULL,
            duration               TEXT NOT NULL,
            red_flag_triggered     INTEGER NOT NULL DEFAULT 0,
            triage_level           TEXT,
            recommended_specialty  TEXT,
            created_at             TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Same data-minimization retention policy as chat_feedback (PDPL: don't
    # keep personal/health data longer than the purpose requires) - one
    # opportunistic reap per process, same pattern as flow_state's below.
    conn.execute("DELETE FROM triage_log WHERE created_at < datetime('now', '-90 days')")
    conn.commit()
    _migrated_triage_log = True


_migrated_annotations = False


def _ensure_annotations_table(conn: sqlite3.Connection) -> None:
    """Backing store for the staff conversation-replay/annotation tool
    (PLAN_PHASE4_FINAL.md, 2026-09-22) — closes the MLOps feedback loop:
    staff correct a misclassified turn, corrections export as new AraBERT
    training rows. Deliberately does NOT duplicate chat_feedback.user_message
    here (references chat_feedback_id instead, decrypted at export time) —
    one row of real patient message content, not two copies drifting apart."""
    global _migrated_annotations
    if _migrated_annotations:
        return
    conn.execute("""
        CREATE TABLE IF NOT EXISTS annotations (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_feedback_id  INTEGER NOT NULL,
            session_id        TEXT,
            original_intent   TEXT,
            original_tier     TEXT,
            corrected_intent  TEXT NOT NULL,
            employee_id       INTEGER NOT NULL,
            username          TEXT NOT NULL,
            created_at        TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(chat_feedback_id)
        )
    """)
    conn.commit()
    _migrated_annotations = True


_migrated_notifications = False


def _ensure_notifications_table(conn: sqlite3.Connection) -> None:
    """Backing store for the proactive follow-up engine (PLAN_PHASE4_FINAL.md,
    2026-09-22) — appointment reminders, post-visit check-ins, refill
    follow-ups, created by api/app.py's APScheduler job and surfaced to the
    patient next time they open the chat (GET /auth/me/notifications), never
    pushed. patient_id-only (no anonymous-booking equivalent — there's no
    account to notify in-app for an anonymous caller)."""
    global _migrated_notifications
    if _migrated_notifications:
        return
    conn.execute("""
        CREATE TABLE IF NOT EXISTS notifications (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id   INTEGER NOT NULL,
            type         TEXT NOT NULL,
            message      TEXT NOT NULL,
            related_type TEXT,
            related_id   INTEGER,
            dismissed    INTEGER NOT NULL DEFAULT 0,
            created_at   TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(patient_id, type, related_type, related_id)
        )
    """)
    conn.commit()
    _migrated_notifications = True


_migrated_flow_state = False


def _ensure_flow_state_table(conn: sqlite3.Connection) -> None:
    """Backing store for persisted multi-step flow state (booking, lookup,
    refill, conversation history) — replaces plain in-memory dicts so state
    survives a server restart."""
    global _migrated_flow_state
    if _migrated_flow_state:
        return
    conn.execute("""
        CREATE TABLE IF NOT EXISTS flow_state (
            session_id TEXT NOT NULL,
            flow_type  TEXT NOT NULL,
            state_json TEXT NOT NULL,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (session_id, flow_type)
        )
    """)
    conn.commit()
    _migrated_flow_state = True


def reap_stale_flow_state(max_age_days: int = 1) -> int:
    """Deletes abandoned flow_state rows older than max_age_days. Returns
    the number of rows deleted.

    Found live (2026-10-20, round-2 Category 2 concurrency investigation):
    this used to run inline inside _ensure_flow_state_table(), gated by
    _migrated_flow_state -- a plain module-level global, not per-connection,
    despite that function's own comment claiming "once per new connection."
    Confirmed via a real second thread with its own genuinely new SQLite
    connection (threading.local()) calling get_db(): a deliberately stale
    row was still present, because the reap only ever runs once per
    PROCESS lifetime, not once per connection as claimed -- stale rows from
    day 2 onward accumulated forever until the process restarted.

    Fixed by pulling this into its own function, run on a fixed interval by
    api/app.py's APScheduler job instead of piggybacking on connection
    creation at all -- same BackgroundScheduler pattern already used for
    chatbot/followup.py's proactive-notification scan, guarded the same way
    inside api/app.py's __main__ block so importing this module (every test
    file does) never starts a background thread."""
    cur = get_db().execute(
        "DELETE FROM flow_state WHERE updated_at < datetime('now', ?)",
        (f'-{max_age_days} day',),
    )
    get_db().commit()
    return cur.rowcount


def get_db() -> sqlite3.Connection:
    if not hasattr(_local, 'conn'):
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=10000")
        _local.conn = conn
    _ensure_doctor_english_names(_local.conn)
    _ensure_doctor_active_column(_local.conn)
    _ensure_patient_auth_column(_local.conn)
    _ensure_employee_auth_columns(_local.conn)
    _ensure_staff_audit_table(_local.conn)
    _ensure_chatbot_booking_table(_local.conn)
    _ensure_tickets_table(_local.conn)
    _ensure_triage_log_table(_local.conn)
    _ensure_annotations_table(_local.conn)
    _ensure_notifications_table(_local.conn)
    _ensure_flow_state_table(_local.conn)
    return _local.conn


def fresh_read() -> sqlite3.Connection:
    """Open a short-lived connection that always sees the latest committed data."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


_WEEKDAY_ORDER = ['الأحد', 'الاثنين', 'الثلاثاء', 'الأربعاء', 'الخميس', 'الجمعة', 'السبت']


def day_in_range(available_days: str, day: str) -> bool:
    """Whether `day` (a canonical Arabic day name) falls within `available_days`,
    which may be 'جميع الأيام', a single day, or an em/en-dash range like
    'الأحد — الخميس'."""
    if not available_days:
        return True
    if any(w in available_days for w in ('جميع', 'كل')):
        return True
    if day in available_days:
        return True
    for dash in ('—', '–', '-'):
        if dash in available_days:
            parts = [p.strip() for p in available_days.split(dash, 1)]
            if (
                len(parts) == 2
                and parts[0] in _WEEKDAY_ORDER
                and parts[1] in _WEEKDAY_ORDER
                and day in _WEEKDAY_ORDER
            ):
                start = _WEEKDAY_ORDER.index(parts[0])
                end = _WEEKDAY_ORDER.index(parts[1])
                target = _WEEKDAY_ORDER.index(day)
                if start <= end:
                    return start <= target <= end
                return target >= start or target <= end
            return False
    return False


def _normalize(text: str) -> str:
    text = _DIACRITICS.sub('', text)
    for src, dst in {'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ة': 'ه', 'ى': 'ي', 'ؤ': 'و', 'ئ': 'ي'}.items():
        text = text.replace(src, dst)
    return text.strip()


def search_faq_ranked(user_input: str, limit: int = 5) -> list[dict]:
    """
    Arabic port of search_kb_ranked from the GP.
    Uses Unicode Arabic tokenization instead of ASCII [a-z0-9].
    Scoring: content-word overlap (stop words excluded) + question/blob SequenceMatcher ratios.
    """
    conn = get_db()
    msg = _normalize(user_input.strip())
    all_tokens = set(re.findall(r'[؀-ۿ]+', msg))
    content_tokens = all_tokens - _STOP_WORDS

    rows = conn.execute('SELECT id, question, answer, category FROM faq').fetchall()
    ranked = []

    for r in rows:
        q = (r['question'] or '').strip()
        a = (r['answer'] or '').strip()
        blob_n = _normalize(f"{q} {a}")

        kb_all = set(re.findall(r'[؀-ۿ]+', blob_n))

        # Strip definite article ال before comparing so تأمين matches التأمين
        msg_roots = {t[2:] if t.startswith('ال') and len(t) > 3 else t for t in content_tokens}

        # Overlap is measured against the FAQ's own question, not the
        # question+answer blob — the answer's extra vocabulary dilutes the
        # ratio in both directions, so a natural, elaborated user message
        # ("...وكم يستوعب؟") was scoring well below threshold against a
        # short, exact-topic question. max() of message-coverage and
        # question-coverage means a short question isn't penalized just
        # because the user added extra clauses beyond its core topic.
        q_n = _normalize(q)
        q_content = set(re.findall(r'[؀-ۿ]+', q_n)) - _STOP_WORDS
        q_roots = {t[2:] if t.startswith('ال') and len(t) > 3 else t for t in q_content}

        # Content-word overlap (most discriminative signal)
        if msg_roots:
            msg_cov = len(msg_roots & q_roots) / len(msg_roots)
            q_cov = len(msg_roots & q_roots) / len(q_roots) if q_roots else 0.0
            overlap = max(msg_cov, q_cov)
        elif all_tokens:
            # Fallback: full token overlap if message is all stop words
            overlap = len(all_tokens & kb_all) / len(all_tokens)
        else:
            overlap = 0.0

        q_ratio = SequenceMatcher(None, msg, q_n).ratio() if q else 0.0
        c_ratio = SequenceMatcher(None, msg, blob_n[:220]).ratio() if blob_n else 0.0

        score = max(
            overlap * 0.65 + q_ratio * 0.35,
            q_ratio * 0.9,
            c_ratio * 0.7,
        )
        if msg and msg in blob_n:
            score = max(score, 0.95)

        ranked.append({
            'id': r['id'],
            'question': q,
            'answer': a,
            'category': r['category'],
            'score': round(min(float(score), 1.0), 4),
        })

    ranked.sort(key=lambda x: x['score'], reverse=True)
    return ranked[:max(1, limit)]


# --- FAQ embedding-based near-miss detection (informational only) ---
#
# Added 2026-10-20 (NLU architecture research pass -- see
# NLU_ARCHITECTURE_RESEARCH_2026-10-20.md finding 1). A general-purpose
# multilingual sentence-embedding model was validated against this
# project's real 52-row FAQ set before anything was wired up: it cleanly
# separates unrelated pairs (cosine ~0.16-0.18) from clear paraphrases
# (cosine ~0.85-0.99), but in the 0.70-0.80 band it does NOT reliably
# distinguish a genuine paraphrase from a topically-adjacent WRONG
# answer. Concretely: "متى اقدر ازور المريض" (when can I visit the
# patient) scored a confusable 0.793 against FAQ #44 ("وش احسن وقت اجي
# للمستشفى" -- actually about avoiding crowded clinic hours, a different
# fact) versus only 0.714 against the genuinely correct FAQ #37 (real
# visiting hours). The originally-proposed design (feed embedding
# similarity directly into search_faq_ranked's score, take the max of
# lexical and embedding) would have let exactly this kind of case
# outrank the correct FAQ and return a wrong canned answer to a patient
# -- unacceptable in a medical-adjacent context. Instead, embedding
# similarity is wired into chatbot/pipeline.py as near-miss LOGGING
# ONLY, alongside the existing tier1_near_miss log line: when the
# lexical scorer's own top score misses FAQ_THRESHOLD, a high-confidence
# embedding near-miss is logged for staff review (to grow FAQ keyword
# coverage over time) but never auto-answers. search_faq_ranked() above
# is completely unchanged -- zero difference in what a patient is ever
# shown.
_EMBEDDING_MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2'
_embedding_model = None
_embedding_model_load_failed = False
_faq_embedding_cache = {'key': None, 'ids': None, 'vectors': None}


def _get_embedding_model():
    """Lazy, process-wide singleton -- same pattern as pipeline.py's AraBERT
    model and chatbot/voice.py's WhisperModel. Returns None (never raises)
    if sentence-transformers isn't installed, or the model can't be
    downloaded/loaded (e.g. no network on first use) -- this feature is
    purely additive/informational, so its absence must never affect the
    chat pipeline itself."""
    global _embedding_model, _embedding_model_load_failed
    if _embedding_model is not None or _embedding_model_load_failed:
        return _embedding_model
    try:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer(_EMBEDDING_MODEL_NAME)
    except Exception:
        _embedding_model_load_failed = True
        _embedding_model = None
    return _embedding_model


def _faq_question_vectors(conn):
    """Builds/reuses a per-process cache of FAQ question embeddings, keyed
    by a hash of the current (id, question) rows so a staff edit via
    POST/PATCH/DELETE /staff/faq/<id> is picked up on the next call
    instead of serving stale vectors. Returns (ids, vectors), or
    (None, None) if the embedding model is unavailable."""
    model = _get_embedding_model()
    if model is None:
        return None, None
    rows = conn.execute('SELECT id, question FROM faq ORDER BY id').fetchall()
    key = tuple((r['id'], r['question']) for r in rows)
    if _faq_embedding_cache['key'] != key:
        ids = [r['id'] for r in rows]
        questions = [_normalize(r['question'] or '') for r in rows]
        vectors = model.encode(questions, normalize_embeddings=True) if questions else None
        _faq_embedding_cache['key'] = key
        _faq_embedding_cache['ids'] = ids
        _faq_embedding_cache['vectors'] = vectors
    return _faq_embedding_cache['ids'], _faq_embedding_cache['vectors']


def _faq_semantic_matches(user_input: str, top_k: int, min_similarity: float) -> list[tuple[int, float]]:
    """Shared top-K embedding-similarity lookup underlying both
    faq_embedding_near_misses() (log-only) and faq_semantic_context()
    (Tier-3 context retrieval) -- just the (faq_id, similarity) pairs in
    descending-similarity order, cut off at the first one below
    min_similarity. Each caller fetches its own columns for the ids
    returned here. Returns [] if the embedding model is unavailable
    (missing dependency, no network on first use, etc.) -- never raises."""
    conn = get_db()
    ids, vectors = _faq_question_vectors(conn)
    if ids is None or vectors is None or len(ids) == 0:
        return []
    model = _get_embedding_model()
    import numpy as np
    msg_n = _normalize(user_input.strip())
    query_vec = model.encode([msg_n], normalize_embeddings=True)[0]
    sims = vectors @ query_vec
    order = np.argsort(-sims)
    out = []
    for idx in order[:top_k]:
        sim = float(sims[idx])
        if sim < min_similarity:
            break
        out.append((ids[idx], sim))
    return out


def faq_embedding_near_misses(user_input: str, limit: int = 3, min_similarity: float = 0.70) -> list[dict]:
    """Informational only -- NEVER used to answer a patient directly, see
    the module-level note above for why. Returns FAQ rows the embedding
    model considers semantically close to user_input even though
    search_faq_ranked()'s lexical score missed them, for staff/log
    review. Returns [] if the embedding model is unavailable -- never raises."""
    matches = _faq_semantic_matches(user_input, limit, min_similarity)
    if not matches:
        return []
    conn = get_db()
    # Found live 2026-10-20 (QA sweep, High finding 3): the ids/similarities
    # above (from _faq_question_vectors()'s cache, built off one SELECT) and
    # this row lookup (a separate, later SELECT) aren't snapshotted together
    # -- a concurrent staff `DELETE /staff/faq/<id>` landing in that narrow
    # window could delete a row between the two queries, and indexing
    # straight into the result would raise KeyError for it. Both this
    # function and faq_semantic_context() below have no exception handling
    # at their call sites, so an uncaught KeyError here used to propagate
    # all the way up to a raw 500 for an ordinary, unrelated patient's chat
    # turn. `.get()` + skip instead of `[...]` + crash: a row that vanished
    # mid-request just isn't a useful candidate anymore.
    rows_by_id = {r['id']: r for r in conn.execute('SELECT id, question FROM faq').fetchall()}
    out = []
    for faq_id, sim in matches:
        row = rows_by_id.get(faq_id)
        if row is None:
            continue
        out.append({
            'id': faq_id,
            'question': row['question'],
            'similarity': round(sim, 4),
        })
    return out


# Added 2026-10-29 (RAG improvement pass). faq_embedding_near_misses() above
# is deliberately log-only -- the module-level note explains why embedding
# similarity was kept out of search_faq_ranked()'s own answer-selection
# score (a loosely-related FAQ can outrank the genuinely correct one in the
# 0.70-0.80 band, and returning it verbatim as a canned answer would be a
# real wrong-answer risk). This function is a different, lower-risk use of
# the same embedding infrastructure: retrieved entries are injected into
# Tier 3's Gemini context as candidate references for the model to
# synthesize from (see chatbot/fallback.py:_build_context()), not returned
# directly -- Gemini's own judgment, the "don't invent facts" system-prompt
# instruction, and the existing grounding check all sit between this
# retrieval and what the patient actually sees. Still a real, if smaller,
# risk (Gemini is instructed to rely on the attached data, so a badly
# mismatched entry is misleading context, not a no-op) -- the context
# section this feeds explicitly tells Gemini to ignore entries that don't
# actually answer the question, and min_similarity defaults deliberately
# conservative rather than maximizing recall.
def faq_semantic_context(user_input: str, top_k: int = 3, min_similarity: float = 0.65) -> list[dict]:
    """Returns up to top_k FAQ (question, answer) pairs semantically related
    to user_input, for Tier-3 context injection. Returns [] if the
    embedding model is unavailable or nothing clears min_similarity --
    never raises, same fail-open-to-nothing-extra posture as
    faq_embedding_near_misses()."""
    matches = _faq_semantic_matches(user_input, top_k, min_similarity)
    if not matches:
        return []
    conn = get_db()
    rows_by_id = {r['id']: r for r in conn.execute('SELECT id, question, answer FROM faq').fetchall()}
    out = []
    for faq_id, sim in matches:
        row = rows_by_id.get(faq_id)
        if row is None:
            continue
        out.append({
            'id': faq_id,
            'question': row['question'],
            'answer': row['answer'],
            'similarity': round(sim, 4),
        })
    return out


# --- Tier-2 intent-level embedding near-miss detection (informational only) ---
#
# Added 2026-10-22 (ENGINE_HALLUCINATION_MITIGATION_RESEARCH_2026-10-22.md).
# The FAQ-level check above (faq_embedding_near_misses) has no Tier-2/intent
# equivalent -- this is that equivalent, reusing the exact same embedding
# model singleton and the exact same max-similarity-against-per-row-
# exemplars design (not a single averaged centroid, for the same reason:
# a centroid would wash out a legitimately-worded but lexically-varied
# intent). The source of exemplars differs because the source data differs:
# data/train_split.csv rather than the live faq table, since training
# phrases (not FAQ questions) are the real analog of "what does intent X
# normally sound like". Cached by the file's mtime rather than a live
# SELECT -- train_split.csv is a static file only touched at retrain time,
# unlike faq rows, which staff edit live via /staff/faq/<id>.
_TRAIN_SPLIT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'train_split.csv')
_intent_exemplar_cache = {'key': None, 'intents': None, 'vectors': None}


def _intent_exemplar_vectors():
    """Builds/reuses a per-process cache of (intent_label, embedding) pairs
    for every row in data/train_split.csv. Returns (intents, vectors) where
    intents[i] is the training label for vectors[i], or (None, None) if the
    embedding model or the file is unavailable -- never raises."""
    model = _get_embedding_model()
    if model is None:
        return None, None
    try:
        mtime = os.path.getmtime(_TRAIN_SPLIT_PATH)
    except OSError:
        return None, None
    if _intent_exemplar_cache['key'] != mtime:
        import csv
        intents, texts = [], []
        with open(_TRAIN_SPLIT_PATH, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                text = (row.get('text') or '').strip()
                intent = (row.get('intent') or '').strip()
                if text and intent:
                    intents.append(intent)
                    texts.append(_normalize(text))
        vectors = model.encode(texts, normalize_embeddings=True) if texts else None
        _intent_exemplar_cache['key'] = mtime
        _intent_exemplar_cache['intents'] = intents
        _intent_exemplar_cache['vectors'] = vectors
    return _intent_exemplar_cache['intents'], _intent_exemplar_cache['vectors']


def intent_embedding_near_miss(user_input: str, predicted_intent: str, min_similarity: float = 0.55) -> dict | None:
    """Informational only -- NEVER gates Tier-2 acceptance (see
    chatbot/pipeline.py's _tier2_accept(), untouched by this function).
    Returns {'intent': predicted_intent, 'similarity': ...} only when the
    max cosine similarity between user_input and predicted_intent's own
    training exemplars is LOW despite AraBERT having predicted this intent
    -- the interesting disagreement case a caller would want to log.
    Returns None when similarity is already high (nothing to flag), when
    no training rows exist for predicted_intent, or when the embedding
    model/file is unavailable. Never raises."""
    intents, vectors = _intent_exemplar_vectors()
    if intents is None or vectors is None:
        return None
    rows = [i for i, label in enumerate(intents) if label == predicted_intent]
    if not rows:
        return None
    import numpy as np
    model = _get_embedding_model()
    msg_n = _normalize(user_input.strip())
    query_vec = model.encode([msg_n], normalize_embeddings=True)[0]
    sims = vectors[rows] @ query_vec
    best = float(np.max(sims))
    if best >= min_similarity:
        return None
    return {'intent': predicted_intent, 'similarity': round(best, 4)}
