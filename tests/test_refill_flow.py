"""
Touches the real seed data/hospital.db — a deliberate, bounded exception to
the rest of the suite's DB-free pattern (same as test_db.py), since patient/
prescription lookups need real fixture data to mean anything.
"""
from chatbot import refill_flow
from chatbot import booking_flow
from chatbot.db import get_db

_PATIENT_WITH_PRESCRIPTIONS = '0551000001'
_PATIENT_WITHOUT_PRESCRIPTIONS = '0551000003'
_UNKNOWN_PHONE = '0509999999'


def _fresh_session_id(suffix: str) -> str:
    return f'test-refill-{suffix}'


def test_full_flow_creates_ticket():
    sid = _fresh_session_id('full')
    refill_flow.start_refill(sid)
    assert refill_flow.is_refill_active(sid) is True

    resp, done = refill_flow.refill_step(sid, _PATIENT_WITH_PRESCRIPTIONS)
    assert done is False
    assert 'أملوديبين' in resp or 'إنداباميد' in resp

    resp, done = refill_flow.refill_step(sid, '1')
    assert done is True
    assert 'تم إرسال طلب إعادة الصرف' in resp
    assert refill_flow.is_refill_active(sid) is False

    ticket_id = int(resp.split('#')[1].split()[0])
    row = get_db().execute('SELECT * FROM tickets WHERE id = ?', (ticket_id,)).fetchone()
    assert row is not None
    assert row['intent'] == 'medication_refill'
    assert row['patient_phone'] == _PATIENT_WITH_PRESCRIPTIONS


def test_authenticated_session_links_ticket_to_patient_id():
    # PLAN_2026-09-22.md item 6, soft-link approach: an authenticated chat
    # session's patient_id rides along and lands on the resulting ticket,
    # with zero change to the phone-lookup flow itself.
    sid = _fresh_session_id('with-patient-id')
    refill_flow.start_refill(sid, patient_id=4242)
    refill_flow.refill_step(sid, _PATIENT_WITH_PRESCRIPTIONS)
    resp, done = refill_flow.refill_step(sid, '1')
    assert done is True

    ticket_id = int(resp.split('#')[1].split()[0])
    row = get_db().execute('SELECT patient_id FROM tickets WHERE id = ?', (ticket_id,)).fetchone()
    assert row['patient_id'] == 4242


def test_anonymous_session_leaves_ticket_patient_id_null():
    sid = _fresh_session_id('anonymous')
    refill_flow.start_refill(sid)  # no patient_id -> None
    refill_flow.refill_step(sid, _PATIENT_WITH_PRESCRIPTIONS)
    resp, done = refill_flow.refill_step(sid, '1')
    assert done is True

    ticket_id = int(resp.split('#')[1].split()[0])
    row = get_db().execute('SELECT patient_id FROM tickets WHERE id = ?', (ticket_id,)).fetchone()
    assert row['patient_id'] is None


def test_invalid_phone_reprompts():
    sid = _fresh_session_id('badphone')
    refill_flow.start_refill(sid)
    resp, done = refill_flow.refill_step(sid, '123')
    assert done is False
    assert refill_flow.is_refill_active(sid) is True


def test_unknown_phone_ends_flow():
    sid = _fresh_session_id('unknown')
    refill_flow.start_refill(sid)
    resp, done = refill_flow.refill_step(sid, _UNKNOWN_PHONE)
    assert done is True
    assert refill_flow.is_refill_active(sid) is False


def test_patient_with_no_prescriptions_ends_flow():
    sid = _fresh_session_id('noscripts')
    refill_flow.start_refill(sid)
    resp, done = refill_flow.refill_step(sid, _PATIENT_WITHOUT_PRESCRIPTIONS)
    assert done is True
    assert 'لا توجد وصفات' in resp
    assert refill_flow.is_refill_active(sid) is False


def test_invalid_medicine_choice_reprompts():
    sid = _fresh_session_id('badchoice')
    refill_flow.start_refill(sid)
    refill_flow.refill_step(sid, _PATIENT_WITH_PRESCRIPTIONS)
    resp, done = refill_flow.refill_step(sid, '99')
    assert done is False
    assert refill_flow.is_refill_active(sid) is True


def test_cancel_ends_flow_at_phone_step():
    sid = _fresh_session_id('cancel-phone')
    refill_flow.start_refill(sid)
    resp, done = refill_flow.refill_step(sid, 'إلغاء')
    assert done is True
    assert 'تم إلغاء' in resp
    assert refill_flow.is_refill_active(sid) is False


def test_cancel_ends_flow_at_medicine_choice_step():
    sid = _fresh_session_id('cancel-choice')
    refill_flow.start_refill(sid)
    refill_flow.refill_step(sid, _PATIENT_WITH_PRESCRIPTIONS)
    resp, done = refill_flow.refill_step(sid, 'لا أريد')
    assert done is True
    assert 'تم إلغاء' in resp
    assert refill_flow.is_refill_active(sid) is False


# Found live (2026-10-20, round-2 typing sweep): refill_step()'s cancel
# check matched ANY of _CANCEL_WORDS as a bare substring with no regard for
# the rest of the message -- a patient mid-refill typing "الغاء موعد"
# (meaning their OTHER, already-existing real appointment) had the refill
# request silently killed instead of ever reaching the real
# booking_flow.start_cancel() flow. Fixed via _mentions_appointment() --
# refill never mentions موعد/حجز in its own prompts, so its presence is a
# strong signal the patient means something else entirely.
def test_cancel_with_appointment_mention_redirects_to_booking_cancel_flow():
    sid = _fresh_session_id('redirect-phone-step')
    refill_flow.start_refill(sid)
    resp, done = refill_flow.refill_step(sid, 'الغاء موعد')
    assert done is False
    assert refill_flow.is_refill_active(sid) is False
    assert booking_flow.is_cancel_active(sid) is True
    assert 'رقم جوالك' in resp
    booking_flow._CANCEL.pop(sid, None)


def test_cancel_with_appointment_mention_redirects_at_medicine_choice_step_too():
    sid = _fresh_session_id('redirect-medicine-step')
    refill_flow.start_refill(sid)
    refill_flow.refill_step(sid, _PATIENT_WITH_PRESCRIPTIONS)
    resp, done = refill_flow.refill_step(sid, 'ابغى الغي حجز الموعد الثاني')
    assert done is False
    assert refill_flow.is_refill_active(sid) is False
    assert booking_flow.is_cancel_active(sid) is True
    booking_flow._CANCEL.pop(sid, None)


def test_cancel_without_appointment_mention_still_ends_refill_plainly():
    # Control: a plain cancel word with no appointment vocabulary must NOT
    # be redirected -- same assertion test_cancel_ends_flow_at_phone_step
    # already makes, repeated here right next to the redirect tests so the
    # contrast between the two paths is explicit in one place.
    sid = _fresh_session_id('plain-cancel-control')
    refill_flow.start_refill(sid)
    resp, done = refill_flow.refill_step(sid, 'إلغاء')
    assert done is True
    assert 'تم إلغاء' in resp
    assert booking_flow.is_cancel_active(sid) is False


# Found live (2026-10-20, multi-slot audit): start_refill() had no
# trigger_text parameter at all, unlike booking_flow.start() -- the Tier-0
# refill trigger message was discarded entirely, even when it bundled a
# phone number, forcing the patient to retype it immediately.
def test_start_refill_extracts_bundled_phone_from_trigger_text():
    sid = _fresh_session_id('trigger-bundled-phone')
    resp = refill_flow.start_refill(sid, trigger_text=f'أبي أجدد وصفتي رقم جوالي {_PATIENT_WITH_PRESCRIPTIONS}')
    assert 'أملوديبين' in resp or 'إنداباميد' in resp
    assert refill_flow._REFILL_SESSIONS[sid]['state'] == 'await_medicine_choice'
    refill_flow._REFILL_SESSIONS.pop(sid, None)


def test_start_refill_without_a_phone_in_trigger_text_falls_through_normally():
    # No phone present -- must behave exactly as before this fix, asking
    # for the phone number rather than erroring or skipping a step.
    sid = _fresh_session_id('trigger-no-phone')
    resp = refill_flow.start_refill(sid, trigger_text='أبي أجدد وصفتي')
    assert 'رقم جوالك' in resp
    assert refill_flow._REFILL_SESSIONS[sid]['state'] == 'await_phone'
    refill_flow._REFILL_SESSIONS.pop(sid, None)


# Found live (2026-10-20, multi-slot audit): normalize_phone() on the
# ENTIRE message concatenates every digit run it finds -- a phone bundled
# with a remembered prescription/medicine number got glued into one
# garbage digit string that failed validation, even though the phone
# itself was typed correctly. Same bug class, same fix, booking_flow.py's
# lookup_step()/cancel_step() already got on 2026-10-20.
def test_await_phone_extracts_bundled_phone_despite_extra_digits():
    sid = _fresh_session_id('bundled-phone-await')
    refill_flow.start_refill(sid)
    resp, done = refill_flow.refill_step(
        sid, f'رقم جوالي {_PATIENT_WITH_PRESCRIPTIONS} ووصفتي القديمة رقم 3'
    )
    assert done is False
    assert 'أملوديبين' in resp or 'إنداباميد' in resp
    refill_flow._REFILL_SESSIONS.pop(sid, None)


# Found live (2026-10-20, dialogue-flow research pass): await_medicine_
# choice used a bare `re.search(r'\d+', user_input)` -- the identical
# digit-anywhere-in-the-message overreach bug booking_flow.py/triage_flow.py/
# disambiguation_flow.py all already fixed for their own index matching.
def test_medicine_choice_ignores_a_stray_digit_in_an_unrelated_sentence():
    sid = _fresh_session_id('medicine-stray-digit')
    refill_flow.start_refill(sid)
    refill_flow.refill_step(sid, _PATIENT_WITH_PRESCRIPTIONS)
    resp, done = refill_flow.refill_step(sid, 'عندي موعد الساعة 1 الظهر')
    assert done is False
    assert 'يرجى اختيار رقم صحيح' in resp
    refill_flow._REFILL_SESSIONS.pop(sid, None)


def test_medicine_choice_still_resolves_filler_word_and_punctuated_index():
    # Control: the legitimate shapes this gate must still accept.
    sid = _fresh_session_id('medicine-filler-word')
    refill_flow.start_refill(sid)
    refill_flow.refill_step(sid, _PATIENT_WITH_PRESCRIPTIONS)
    resp, done = refill_flow.refill_step(sid, 'رقم 1')
    assert done is True
    assert 'تم إرسال طلب إعادة الصرف' in resp


# Found live (2026-10-20, dialogue-flow research pass): _INVISIBLE_CHARS
# was already defined in this file (used by _extract_bundled_phone()) but
# _normalize() -- what _is_cancel()/_mentions_appointment() actually match
# against -- never called it.
def test_cancel_word_with_zero_width_space_still_cancels():
    sid = _fresh_session_id('zwsp-cancel')
    refill_flow.start_refill(sid)
    zwsp = '​'
    resp, done = refill_flow.refill_step(sid, f'الغا{zwsp}ء')
    assert done is True
    assert 'تم إلغاء' in resp
