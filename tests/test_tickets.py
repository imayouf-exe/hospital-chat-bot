from chatbot.db import get_db
from chatbot.tickets import create_ticket

_SID = 'ticket-dedup-test'


def _cleanup():
    db = get_db()
    db.execute("DELETE FROM tickets WHERE session_id LIKE 'ticket-dedup-test%'")
    db.commit()


# Found live (2026-10-20, round-2 typing sweep): create_ticket() had no
# dedup guard at all -- sending the exact same complaint twice in one
# session (a double-tap send, a retried request after a dropped response,
# or just re-pasting the same text) silently created two separate tickets.
def test_identical_message_same_session_deduped():
    _cleanup()
    try:
        tid1 = create_ticket(_SID, 'complaint', 'الممرضة كانت فظة معي')
        tid2 = create_ticket(_SID, 'complaint', 'الممرضة كانت فظة معي')
        assert tid1 == tid2
    finally:
        _cleanup()


def test_different_message_same_session_not_deduped():
    _cleanup()
    try:
        tid1 = create_ticket(_SID, 'complaint', 'الممرضة كانت فظة معي')
        tid2 = create_ticket(_SID, 'complaint', 'تأخر موعدي أكثر من ساعتين')
        assert tid1 != tid2
    finally:
        _cleanup()


def test_different_intent_same_message_not_deduped():
    _cleanup()
    try:
        tid1 = create_ticket(_SID, 'complaint', 'نفس النص بالضبط')
        tid2 = create_ticket(_SID, 'second_opinion', 'نفس النص بالضبط')
        assert tid1 != tid2
    finally:
        _cleanup()


def test_different_session_same_message_not_deduped():
    _cleanup()
    try:
        tid1 = create_ticket(_SID, 'complaint', 'نفس الشكوى')
        tid2 = create_ticket(_SID + '-other', 'complaint', 'نفس الشكوى')
        assert tid1 != tid2
    finally:
        _cleanup()
        get_db().execute("DELETE FROM tickets WHERE session_id = ?", (_SID + '-other',))
        get_db().commit()


def test_closed_ticket_does_not_dedupe_a_resend():
    # A new identical complaint after staff already closed the first one
    # is a fresh report, not a duplicate of resolved work.
    _cleanup()
    try:
        db = get_db()
        tid1 = create_ticket(_SID, 'complaint', 'شكوى متكررة بعد الإغلاق')
        db.execute("UPDATE tickets SET status = 'مُغلق' WHERE id = ?", (tid1,))
        db.commit()
        tid2 = create_ticket(_SID, 'complaint', 'شكوى متكررة بعد الإغلاق')
        assert tid1 != tid2
    finally:
        _cleanup()


def test_ticket_outside_dedup_window_not_deduped():
    _cleanup()
    try:
        db = get_db()
        tid1 = create_ticket(_SID, 'complaint', 'شكوى قديمة')
        db.execute(
            "UPDATE tickets SET created_at = datetime('now', '-11 minutes') WHERE id = ?",
            (tid1,),
        )
        db.commit()
        tid2 = create_ticket(_SID, 'complaint', 'شكوى قديمة')
        assert tid1 != tid2
    finally:
        _cleanup()
