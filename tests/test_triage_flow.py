"""
chatbot/triage_flow.py has a deliberately narrow, fully enumerable input
space (PLAN_PHASE3_SCOPING.md) — unlike the AraBERT classifier, every
(body_area, symptom, severity, duration, red_flag_answer) combination can
actually be checked, so this suite is exhaustive on the safety-critical
pieces (red-flag routing, triage-level table) rather than just spot-checked.
"""
import pytest
from chatbot.db import get_db
from chatbot.triage_flow import (
    _TAXONOMY, _BODY_AREAS, _SEVERITIES, _DURATIONS,
    _triage_level, _match_choice, _is_yes, _normalize,
    is_active, start, step, _SESSIONS,
)


def _cleanup(session_id: str):
    _SESSIONS.pop(session_id, None)
    get_db().execute("DELETE FROM triage_log WHERE session_id = ?", (session_id,))
    get_db().commit()


# ── Data integrity — every taxonomy entry has a real, bookable specialty ────

_REAL_SPECIALTIES = {
    r['Specialization'] for r in get_db().execute(
        "SELECT DISTINCT Specialization FROM doctor WHERE Is_Active = 1"
    ).fetchall()
}


def test_every_symptom_maps_to_a_real_active_specialty():
    for area, symptoms in _TAXONOMY.items():
        for symptom, cfg in symptoms.items():
            assert cfg['specialty'] in _REAL_SPECIALTIES, (area, symptom, cfg['specialty'])


def test_every_symptom_has_a_nonempty_red_flag_question():
    for area, symptoms in _TAXONOMY.items():
        for symptom, cfg in symptoms.items():
            assert cfg['red_flag_q'].strip(), (area, symptom)


def test_taxonomy_is_narrow_per_scoping_doc():
    assert 5 <= len(_BODY_AREAS) <= 6
    for area, symptoms in _TAXONOMY.items():
        assert 3 <= len(symptoms) <= 4, area


# ── _triage_level() — exhaustive over the full severity x duration matrix ──

@pytest.mark.parametrize("duration", _DURATIONS)
def test_severe_is_always_urgent(duration):
    assert _triage_level('شديد', duration) == 'قريب'


@pytest.mark.parametrize("duration", ['أقل من يوم', 'يوم إلى 3 أيام'])
def test_moderate_short_duration_is_routine(duration):
    assert _triage_level('متوسط', duration) == 'عادي'


def test_moderate_long_duration_is_urgent():
    assert _triage_level('متوسط', 'أكثر من 3 أيام') == 'قريب'


@pytest.mark.parametrize("duration", _DURATIONS)
def test_mild_is_always_routine(duration):
    assert _triage_level('خفيف', duration) == 'عادي'


# ── _match_choice() ──────────────────────────────────────────────────────

def test_match_choice_by_number():
    assert _match_choice('2', ['أ', 'ب', 'ج']) == 'ب'


def test_match_choice_by_arabic_indic_digit():
    assert _match_choice('٢', ['أ', 'ب', 'ج']) == 'ب'


def test_match_choice_by_exact_text():
    assert _match_choice('صداع', list(_TAXONOMY['الرأس'].keys())) == 'صداع'


def test_match_choice_out_of_range_number_fails():
    assert _match_choice('9', ['أ', 'ب']) is None


def test_match_choice_gibberish_fails():
    assert _match_choice('xyz123', ['أ', 'ب']) is None


# Found live (2026-10-20, symptom-check typing sweep): the plain
# `^\s*(\d)\s*$` anchor only matched a BARE digit with nothing else at all —
# "1." / "1)" / "رقم 1" (all natural, common ways to answer a numbered
# list) were silently rejected as unrecognized instead of resolving to
# index 0. Mirrors booking_flow.py's already-proven `_looks_like_bare_index`
# fix for the identical bug there.
def test_match_choice_trailing_period_still_matches():
    assert _match_choice('1.', ['أ', 'ب', 'ج']) == 'أ'


def test_match_choice_trailing_paren_still_matches():
    assert _match_choice('1)', ['أ', 'ب', 'ج']) == 'أ'


def test_match_choice_with_filler_word_still_matches():
    assert _match_choice('رقم 2', ['أ', 'ب', 'ج']) == 'ب'


def test_match_choice_pasted_multiline_digit_still_matches():
    assert _match_choice('1\nشكراً', ['أ', 'ب', 'ج']) == 'أ'


def test_match_choice_digit_embedded_in_unrelated_sentence_does_not_match():
    # Guards against the fix above being too aggressive — a digit that's
    # genuinely part of a longer, unrelated sentence must not be misread as
    # a deliberate index answer. Uses real multi-character choices (unlike
    # the single-letter ['أ','ب','ج'] dummies used elsewhere in this file)
    # since a single-letter choice can otherwise coincidentally substring-
    # match almost anything, unrelated to this test's actual point.
    assert _match_choice('عندي ألم من 2 أيام تقريباً', list(_TAXONOMY['الرأس'].keys())) is None


# Found live (2026-10-20, symptom-check typing sweep): a zero-width space
# pasted mid-word wasn't stripped — the same bug class already fixed in
# booking_flow.py's own copy of _normalize() (2026-10-15) but never carried
# over to this file's independent copy.
def test_normalize_strips_zero_width_space():
    assert _normalize('قل​ب') == 'قلب'


def test_match_choice_zero_width_space_still_matches():
    assert _match_choice('صد​اع', list(_TAXONOMY['الرأس'].keys())) == 'صداع'


# ── _is_yes() ────────────────────────────────────────────────────────────

def test_is_yes_recognizes_yes_words():
    assert _is_yes('نعم') is True
    assert _is_yes('أيوه') is True


def test_is_yes_recognizes_no_words():
    assert _is_yes('لا') is False


def test_is_yes_unclear_returns_none():
    assert _is_yes('ربما') is None


# Found live (2026-10-16, triage flow QA sweep — flagged Critical): a bare
# "مو" token alone IS a legitimate standalone "no", but "مو متأكد"/"مو عارف"
# ("not sure"/"don't know") tokenizes to include that same "مو" token,
# silently misreading hedged uncertainty as a confident "no" — at the
# red-flag question, the single most safety-critical branch in this flow.
def test_is_yes_uncertainty_phrase_is_not_a_no():
    assert _is_yes('مو متأكد') is None
    assert _is_yes('مو عارف') is None
    assert _is_yes('مو واثق') is None


def test_is_yes_bare_mo_is_still_a_no():
    # The fix must not break the legitimate standalone case this builds on.
    assert _is_yes('مو') is False


# Found live (2026-10-20, multi-slot audit, Tier 3): split() on whitespace
# alone left trailing punctuation glued to its token -- "نعم،" (comma
# attached directly, no space, a completely natural way to answer) never
# matched the bare "نعم" in _YES_WORDS, re-asking "يرجى الإجابة بـ نعم أو
# لا" instead of recognizing an obvious yes -- at the red-flag question,
# the single most safety-critical branch in this flow.
def test_is_yes_recognizes_comma_attached_replies():
    assert _is_yes('نعم،') is True
    assert _is_yes('لا،') is False
    assert _is_yes('لا.') is False


# ── Full flow: happy path, no red flag, declines booking ────────────────────

def test_full_flow_no_red_flag_declines_booking():
    sid = 'triage-test-decline'
    _cleanup(sid)
    try:
        assert is_active(sid) is False
        resp = start(sid)
        assert is_active(sid) is True
        assert 'الرأس' in resp

        resp, done, handoff = step(sid, 'الرأس')
        assert done is False and handoff is None
        assert 'صداع' in resp

        resp, done, handoff = step(sid, 'صداع')
        assert done is False
        assert 'خفيف' in resp

        resp, done, handoff = step(sid, 'خفيف')
        assert done is False
        assert 'أقل من يوم' in resp

        resp, done, handoff = step(sid, 'أقل من يوم')
        assert done is False
        assert 'نعم' in resp and 'لا' in resp  # the red-flag question ends with (نعم / لا)

        resp, done, handoff = step(sid, 'لا')  # no red flag present
        assert done is False and handoff is None
        assert '[عادي]' in resp
        assert 'أعصاب' in resp  # recommended specialty for صداع

        resp, done, handoff = step(sid, 'لا')  # decline booking offer
        assert done is True
        assert handoff is None
        assert is_active(sid) is False

        row = get_db().execute(
            "SELECT red_flag_triggered, triage_level, recommended_specialty FROM triage_log "
            "WHERE session_id = ? ORDER BY id DESC LIMIT 1", (sid,)
        ).fetchone()
        assert row['red_flag_triggered'] == 0
        assert row['triage_level'] == 'عادي'
        assert row['recommended_specialty'] == 'أعصاب'
    finally:
        _cleanup(sid)


# ── Full flow: happy path, no red flag, accepts booking → handoff ───────────

def test_full_flow_no_red_flag_accepts_booking_hands_off_specialty():
    sid = 'triage-test-accept'
    _cleanup(sid)
    try:
        start(sid, patient_id=99)
        step(sid, 'الصدر')
        step(sid, 'ألم في الصدر')
        step(sid, 'شديد')
        step(sid, 'أقل من يوم')
        resp, done, handoff = step(sid, 'لا')  # no red flag
        assert '[قريب]' in resp  # severe always escalates regardless of duration

        resp, done, handoff = step(sid, 'نعم')  # accept booking
        assert done is True
        assert handoff == {'specialty': 'قلبية وصدرية'}
    finally:
        _cleanup(sid)


# ── Red-flag path — the safety-critical branch ───────────────────────────

def test_red_flag_yes_short_circuits_to_emergency():
    sid = 'triage-test-emergency'
    _cleanup(sid)
    try:
        start(sid)
        step(sid, 'البطن')
        step(sid, 'ألم في البطن')
        step(sid, 'شديد')
        step(sid, 'أقل من يوم')
        resp, done, handoff = step(sid, 'نعم')  # red flag present
        assert done is True
        assert handoff is None
        assert '[طارئ]' in resp
        assert '997' in resp
        assert is_active(sid) is False

        row = get_db().execute(
            "SELECT red_flag_triggered, triage_level FROM triage_log "
            "WHERE session_id = ? ORDER BY id DESC LIMIT 1", (sid,)
        ).fetchone()
        assert row['red_flag_triggered'] == 1
        assert row['triage_level'] is None
    finally:
        _cleanup(sid)


@pytest.mark.parametrize("area", _BODY_AREAS)
def test_every_body_area_red_flag_yes_reaches_emergency(area):
    """Exhaustive safety check: for every single symptom in the taxonomy,
    answering 'yes' to its red-flag question must reach the emergency
    message and must never silently fall through to a normal triage
    result. This is exactly the kind of check the AraBERT classifier can
    never have (its input space isn't enumerable) — the whole point of
    keeping this flow deterministic."""
    for symptom in _TAXONOMY[area]:
        sid = f'triage-exhaustive-{area}-{symptom}'
        _cleanup(sid)
        start(sid)
        step(sid, area)
        step(sid, symptom)
        step(sid, 'متوسط')
        step(sid, 'يوم إلى 3 أيام')
        resp, done, handoff = step(sid, 'نعم')
        assert done is True
        assert handoff is None
        assert '[طارئ]' in resp
        _cleanup(sid)


# ── Invalid input re-prompts without advancing state ─────────────────────

def test_invalid_body_area_reprompts():
    sid = 'triage-test-invalid-area'
    _cleanup(sid)
    try:
        start(sid)
        resp, done, handoff = step(sid, 'شيء غريب')
        assert done is False
        assert 'لم أتعرف' in resp
        assert _SESSIONS[sid]['state'] == 'await_body_area'
    finally:
        _cleanup(sid)


def test_unclear_red_flag_answer_reprompts_without_advancing():
    sid = 'triage-test-unclear-redflag'
    _cleanup(sid)
    try:
        start(sid)
        step(sid, 'الجلد')
        step(sid, 'طفح جلدي')
        step(sid, 'خفيف')
        step(sid, 'أقل من يوم')
        resp, done, handoff = step(sid, 'ربما')
        assert done is False
        assert 'نعم أو لا' in resp
        assert _SESSIONS[sid]['state'] == 'await_red_flag'
    finally:
        _cleanup(sid)


# Found live (2026-10-16, triage flow QA sweep — flagged Critical): "مو
# متأكد" ("not sure") at the red-flag question was silently read as a
# confident "no" (the bare "مو" token alone matched _NO_WORDS), dismissing a
# genuine red flag instead of re-asking. The single most safety-critical
# branch in this flow.
def test_uncertain_red_flag_answer_reprompts_instead_of_dismissing_red_flag():
    sid = 'triage-test-uncertain-redflag'
    _cleanup(sid)
    try:
        start(sid)
        step(sid, 'الرأس')
        step(sid, 'صداع')
        step(sid, 'متوسط')
        step(sid, 'يوم إلى 3 أيام')
        resp, done, handoff = step(sid, 'مو متأكد')
        assert done is False
        assert handoff is None
        assert 'نعم أو لا' in resp
        assert _SESSIONS[sid]['state'] == 'await_red_flag'
        assert '[طارئ]' not in resp and '[عادي]' not in resp and '[قريب]' not in resp
    finally:
        _cleanup(sid)


# Found live (2026-10-16, 6-agent QA sweep, agent 2): this was the only
# ambiguous-answer branch in the whole flow that didn't re-prompt — it
# silently fell through to "no" and dropped the booking handoff.
def test_unclear_book_offer_answer_reprompts_without_dropping_handoff():
    sid = 'triage-test-unclear-bookoffer'
    _cleanup(sid)
    try:
        start(sid)
        step(sid, 'الصدر')
        step(sid, 'ألم في الصدر')
        step(sid, 'شديد')
        step(sid, 'أقل من يوم')
        step(sid, 'لا')  # no red flag -> reaches await_book_offer
        resp, done, handoff = step(sid, 'ربما')
        assert done is False
        assert handoff is None
        assert 'نعم أو لا' in resp
        assert _SESSIONS[sid]['state'] == 'await_book_offer'

        resp, done, handoff = step(sid, 'نعم')
        assert done is True
        assert handoff == {'specialty': 'قلبية وصدرية'}
    finally:
        _cleanup(sid)


# Found live (2026-10-16, triage flow QA sweep — flagged Critical): same
# "مو" token bug as the red-flag case above, reproduced at the book-offer
# step too — "مو متأكد" silently dropped the booking handoff instead of
# re-prompting.
def test_uncertain_book_offer_answer_reprompts_without_dropping_handoff():
    sid = 'triage-test-uncertain-bookoffer'
    _cleanup(sid)
    try:
        start(sid)
        step(sid, 'الصدر')
        step(sid, 'خفقان')
        step(sid, 'خفيف')
        step(sid, 'أقل من يوم')
        step(sid, 'لا')  # no red flag -> reaches await_book_offer
        resp, done, handoff = step(sid, 'مو متأكد')
        assert done is False
        assert handoff is None
        assert 'نعم أو لا' in resp
        assert _SESSIONS[sid]['state'] == 'await_book_offer'
    finally:
        _cleanup(sid)


# ── Cancel at any state clears the session ───────────────────────────────

def test_cancel_mid_flow_clears_session():
    sid = 'triage-test-cancel'
    _cleanup(sid)
    try:
        start(sid)
        step(sid, 'الظهر')
        resp, done, handoff = step(sid, 'إلغاء')
        assert done is True
        assert handoff is None
        assert is_active(sid) is False
    finally:
        _cleanup(sid)


# ── Cancel-word + appointment-vocabulary collision (round 2, 2026-10-20) ──
# _CANCEL_WORDS is the exact same list pre_classifier.py uses to detect a
# fresh cancel_appointment intent -- a patient mid-triage who types "الغاء
# موعد" meaning "cancel my OTHER real appointment" must not have the
# in-progress symptom check silently killed before it ever reaches a
# red-flag screening.

def test_cancel_word_with_appointment_vocabulary_does_not_kill_triage():
    sid = 'triage-test-cancel-collision-1'
    _cleanup(sid)
    try:
        start(sid)
        step(sid, 'الرأس')
        resp, done, handoff = step(sid, 'صداع')
        resp, done, handoff = step(sid, 'الغاء موعد')
        assert done is False
        assert is_active(sid) is True
        assert 'لم أفهم الإجابة' in resp  # re-prompted the severity question, not cancelled
    finally:
        _cleanup(sid)


def test_genuine_cancel_word_alone_still_cancels_triage():
    sid = 'triage-test-cancel-collision-2'
    _cleanup(sid)
    try:
        start(sid)
        step(sid, 'الرأس')
        step(sid, 'صداع')
        resp, done, handoff = step(sid, 'الغاء')
        assert done is True
        assert is_active(sid) is False
        assert 'تم إلغاء فحص الأعراض' in resp
    finally:
        _cleanup(sid)


def test_cancel_with_appointment_word_at_book_offer_still_ends_session():
    # await_book_offer is deliberately exempted -- "موعد"/"حجز" are normal
    # vocabulary there (the bot just asked about booking one), and either a
    # real cancel or a "لا" ends the session identically either way.
    sid = 'triage-test-cancel-collision-3'
    _cleanup(sid)
    try:
        start(sid)
        step(sid, 'الرأس')
        step(sid, 'طنين بالأذن')
        step(sid, 'خفيف')
        step(sid, 'أقل من يوم')
        resp, done, handoff = step(sid, 'لا')  # no red flag -> result + booking offer
        assert 'هل تود حجز موعد الآن' in resp
        resp, done, handoff = step(sid, 'الغاء موعد')
        assert done is True
        assert handoff is None
        assert is_active(sid) is False
        assert 'تم إلغاء فحص الأعراض' in resp
    finally:
        _cleanup(sid)
