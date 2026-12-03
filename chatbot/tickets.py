from chatbot.db import get_db

# Intents that automatically escalate to a human staff ticket
TRIGGER_INTENTS = {'complaint', 'second_opinion', 'human_escalation'}


def _ensure_table():
    # Schema now lives in chatbot/db.py:_ensure_tickets_table(), run
    # automatically by get_db() — kept as a thin wrapper so existing call
    # sites below don't need to change (same pattern as
    # booking_flow.py:_ensure_table()).
    get_db()


_DEDUP_WINDOW_MINUTES = 10


def create_ticket(
    session_id: str, intent: str, message: str,
    patient_phone: str | None = None, patient_id: int | None = None,
) -> int:
    """Found live (2026-10-20, round-2 typing sweep): no dedup existed at
    all — sending the exact same complaint twice in one session (plausible:
    a double-tap send, a retried request after a dropped response, or just
    re-pasting the same text) silently created two separate tickets for
    staff to work, with the patient having no way to know a duplicate was
    filed. Guarded narrowly: only an identical message, same session_id,
    same intent, not yet closed by staff (still 'مفتوح' or 'قيد المعالجة',
    i.e. status != 'مُغلق'), within the last _DEDUP_WINDOW_MINUTES — not a
    broad "same patient, similar complaint" fuzzy match, since two genuinely
    different complaints from the same patient (even worded similarly)
    must each get their own ticket. Returns the existing ticket's id
    instead of inserting a new row when this matches."""
    _ensure_table()
    db = get_db()
    existing = db.execute(
        "SELECT id FROM tickets WHERE session_id = ? AND intent = ? AND message = ? "
        "AND status != 'مُغلق' "
        "AND julianday('now') - julianday(created_at) <= ? / (24.0 * 60.0) "
        "ORDER BY created_at DESC LIMIT 1",
        (session_id, intent, message, _DEDUP_WINDOW_MINUTES),
    ).fetchone()
    if existing:
        return existing['id']

    cur = db.execute(
        "INSERT INTO tickets (session_id, intent, message, patient_phone, patient_id) VALUES (?, ?, ?, ?, ?)",
        (session_id, intent, message, patient_phone, patient_id),
    )
    db.commit()
    return cur.lastrowid


def get_all_tickets(status: str | None = None) -> list[dict]:
    _ensure_table()
    if status:
        rows = get_db().execute(
            "SELECT * FROM tickets WHERE status = ? ORDER BY created_at DESC", (status,)
        ).fetchall()
    else:
        rows = get_db().execute(
            "SELECT * FROM tickets ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def update_ticket(ticket_id: int, status: str | None = None, staff_note: str | None = None) -> bool:
    _ensure_table()
    fields, values = [], []
    if status:
        fields.append("status = ?")
        values.append(status)
    if staff_note is not None:
        fields.append("staff_note = ?")
        values.append(staff_note)
    if not fields:
        return False
    fields.append("updated_at = CURRENT_TIMESTAMP")
    values.append(ticket_id)
    get_db().execute(f"UPDATE tickets SET {', '.join(fields)} WHERE id = ?", values)
    get_db().commit()
    return True
