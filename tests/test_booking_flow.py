import pytest
from unittest.mock import patch
from chatbot.booking_flow import (
    _looks_like_time, _extract_time_phrase, _parse_day, _generate_booking_code, _ensure_table,
    _save_booking, SlotTakenError, start, step, _SESSIONS, start_cancel, cancel_step,
    start_lookup, lookup_step, is_lookup_active,
    detect_bare_specialty_request, bookable_specialties, _looks_like_doctor_question,
)
from datetime import date, timedelta
from chatbot.db import get_db


def _cleanup_slot_test_bookings():
    db = get_db()
    db.execute("DELETE FROM chatbot_booking WHERE patient_phone LIKE '0599991%'")
    db.commit()


def test_digit_present_looks_like_time():
    assert _looks_like_time('10 صباحاً') is True
    assert _looks_like_time('2') is True


def test_time_of_day_word_looks_like_time():
    assert _looks_like_time('صباح') is True
    assert _looks_like_time('العصر') is True


def test_english_garbage_does_not_look_like_time():
    # regression: await_time used to accept ANY input with zero validation
    assert _looks_like_time('whatever works for you lol') is False


def test_empty_does_not_look_like_time():
    assert _looks_like_time('') is False


def test_generate_booking_code_format():
    _ensure_table()
    db = get_db()
    code = _generate_booking_code(db)
    assert len(code) == 5
    assert code.isdigit()


def test_generate_booking_code_retries_on_collision():
    _ensure_table()
    db = get_db()
    db.execute("INSERT INTO chatbot_booking (booking_code) VALUES ('00001')")
    db.commit()

    calls = {'n': 0}

    def fake_randint(a, b):
        calls['n'] += 1
        return 1 if calls['n'] == 1 else 54321  # first attempt collides, second doesn't

    with patch('chatbot.booking_flow.random.randint', side_effect=fake_randint):
        code = _generate_booking_code(db)
    assert code == '54321'
    assert calls['n'] == 2

    db.execute("DELETE FROM chatbot_booking WHERE booking_code = '00001'")
    db.commit()


def test_await_day_rejects_day_doctor_does_not_work():
    sid = 'test-day-validation-1'
    start(sid)
    # عظام has exactly one active doctor (د. محمد العمري, Available_Days:
    # الاثنين، الأربعاء) — auto-selected, no separate doctor-pick step.
    resp, done, _ = step(sid, 'عظام')
    assert 'اخترت' in resp
    resp, done, _ = step(sid, 'السبت')  # doctor doesn't work Saturday
    assert done is False
    assert 'غير متاح' in resp
    assert _SESSIONS[sid]['state'] == 'await_day'


def test_await_day_accepts_day_doctor_works():
    sid = 'test-day-validation-2'
    start(sid)
    step(sid, 'عظام')  # single doctor, auto-selected
    resp, done, _ = step(sid, 'الاثنين')  # doctor works Monday
    assert done is False
    assert 'الوقت المناسب' in resp
    assert _SESSIONS[sid]['state'] == 'await_time'
    _SESSIONS.pop(sid, None)


# Found live (2026-10-16, Chrome typing test): answering "ما اليوم المفضل
# لديك؟" with day AND time together had the time silently discarded — the
# day was accepted but await_time still asked again from scratch.
def test_extract_time_phrase_pulls_time_out_of_longer_text():
    assert _extract_time_phrase('الاثنين الساعة 4 العصر') == '4 العصر'
    assert _extract_time_phrase('ابي يوم الثلاثاء الساعة 5 مساءً') == '5 مساءً'
    assert _extract_time_phrase('الجمعة الساعة 10:30 ص') == '10:30 ص'


def test_extract_time_phrase_day_name_does_not_leak_into_am_pm_detection():
    # "الخميس"/"الجمعة" themselves contain a bare "م" — must not leak into
    # the extracted phrase and force a false PM reading downstream.
    assert _extract_time_phrase('الخميس الساعة 9') == '9'
    assert _extract_time_phrase('الجمعة') is None


def test_combined_day_and_time_answer_skips_straight_to_phone_step():
    sid = 'test-combined-day-time-1'
    start(sid)
    step(sid, 'عظام')
    resp, done, _ = step(sid, 'الاثنين الساعة 11 صباحاً')
    assert done is False
    assert 'رقم جوالك' in resp
    assert 'الوقت المناسب' not in resp  # never asked for time separately
    assert _SESSIONS[sid]['state'] == 'await_phone'
    assert _SESSIONS[sid]['preferred_time'].startswith('11 صباح')
    _SESSIONS.pop(sid, None)


def test_combined_day_and_time_out_of_range_falls_through_to_asking_time():
    sid = 'test-combined-day-time-2'
    start(sid)
    step(sid, 'عظام')
    resp, done, _ = step(sid, 'الاثنين الساعة 10 مساءً')  # 10pm, out of range
    assert done is False
    assert 'الوقت المناسب' in resp  # falls through to the normal time prompt
    assert _SESSIONS[sid]['state'] == 'await_time'
    # Day was still accepted, not re-asked.
    assert _SESSIONS[sid]['preferred_day'] == 'الاثنين'
    _SESSIONS.pop(sid, None)


def test_combined_day_and_time_unavailable_day_still_rejects_day_first():
    sid = 'test-combined-day-time-3'
    start(sid)
    step(sid, 'عظام')
    resp, done, _ = step(sid, 'السبت الساعة 11 صباحاً')  # Saturday — doctor doesn't work
    assert done is False
    assert 'غير متاح' in resp
    assert _SESSIONS[sid]['state'] == 'await_day'
    _SESSIONS.pop(sid, None)


# Found live (2026-10-19): the user's own message naming the doctor AND
# day AND time together ("دكتور ... يوم الاثنين الساعة 11 صباحاً") had only
# the doctor extracted at await_doctor — the day/time bundled into the same
# sentence were silently discarded, forcing a retype. Mirrors the
# combined-day-time tests above, one step earlier.
#
# باطنية has two active doctors (د. أحمد الشمري and د. سلطان القرني) — used
# here instead of عظام (one doctor, now auto-selected before await_doctor is
# ever entered — see the single-doctor tests further below) so these cases
# actually exercise the await_doctor step's own bundled extraction, not
# await_day's. د. سلطان القرني: الأحد، الاثنين، الثلاثاء | 9:00 ص — 1:00 م.
def test_combined_doctor_day_and_time_answer_skips_straight_to_phone_step():
    sid = 'test-combined-doctor-day-time-1'
    start(sid)
    step(sid, 'باطنية')
    resp, done, _ = step(sid, 'سلطان يوم الاثنين الساعة 11 صباحاً')
    assert done is False
    assert 'رقم جوالك' in resp
    assert 'اليوم المفضل' not in resp  # never asked for the day separately
    assert 'الوقت المناسب' not in resp  # never asked for time separately
    assert _SESSIONS[sid]['state'] == 'await_phone'
    assert _SESSIONS[sid]['preferred_day'] == 'الاثنين'
    assert _SESSIONS[sid]['preferred_time'].startswith('11 صباح')
    _SESSIONS.pop(sid, None)


def test_combined_doctor_day_and_time_out_of_range_falls_through_to_asking_time():
    sid = 'test-combined-doctor-day-time-2'
    start(sid)
    step(sid, 'باطنية')
    resp, done, _ = step(sid, 'سلطان يوم الاثنين الساعة 10 مساءً')  # 10pm, out of range
    assert done is False
    assert 'الوقت المناسب' in resp  # falls through to the normal time prompt
    assert _SESSIONS[sid]['state'] == 'await_time'
    assert _SESSIONS[sid]['preferred_day'] == 'الاثنين'  # day still accepted, not re-asked
    _SESSIONS.pop(sid, None)


def test_combined_doctor_day_and_time_unavailable_day_rejects_day_first():
    sid = 'test-combined-doctor-day-time-3'
    start(sid)
    step(sid, 'باطنية')
    resp, done, _ = step(sid, 'سلطان يوم السبت الساعة 11 صباحاً')  # doctor doesn't work Saturday
    assert done is False
    assert 'غير متاح' in resp
    assert _SESSIONS[sid]['state'] == 'await_day'
    _SESSIONS.pop(sid, None)


def test_doctor_only_answer_still_asks_for_day_separately():
    # No day/time present at all — must behave exactly as before this fix.
    sid = 'test-combined-doctor-day-time-4'
    start(sid)
    step(sid, 'باطنية')
    resp, done, _ = step(sid, 'سلطان')
    assert done is False
    assert 'اليوم المفضل' in resp
    assert _SESSIONS[sid]['state'] == 'await_day'


# Found live (2026-10-20, multi-slot audit, Tier 3): await_time already
# extracted a bundled phone number from the same message as the time, but
# await_day (one step earlier, when day+time BOTH resolve in one message)
# never attempted the same check -- the patient had to retype a phone
# number already given.
def test_combined_day_and_time_also_extracts_a_bundled_phone_and_finalizes():
    sid = 'test-tier3-day-time-phone'
    start(sid)
    step(sid, 'عظام')  # single doctor, auto-selected
    resp, done, booking = step(sid, 'الاثنين الساعة 11 صباحاً ورقم جوالي 0599991111')
    assert done is True
    assert booking is not None
    assert 'تم تسجيل طلبك' in resp or 'تم تسجيل طلب' in resp
    _cleanup_slot_test_bookings()


# Found live (2026-10-20, multi-slot audit, Tier 3): same gap as above, one
# state earlier -- _advance_past_doctor_choice() (shared by await_specialty
# and await_doctor) extracted doctor+day(+time) but never a bundled phone.
def test_doctor_day_time_and_phone_all_bundled_finalizes_immediately():
    sid = 'test-tier3-doctor-day-time-phone'
    start(sid)
    step(sid, 'باطنية')
    resp, done, booking = step(sid, 'سلطان يوم الاثنين الساعة 11 صباحاً جوالي 0599991112')
    assert done is True
    assert booking is not None
    _cleanup_slot_test_bookings()


# Found live (2026-10-20, multi-slot audit, Tier 3): a day/time bundled
# into a multi-doctor specialty message with no doctor named ("باطنية يوم
# الثلاثاء الساعة 9 صباحاً") used to be silently dropped the moment the
# patient was asked to pick a doctor -- now stashed and retried once the
# doctor resolves on the very next turn.
def test_day_and_time_bundled_with_multi_doctor_specialty_survives_to_doctor_step():
    sid = 'test-tier3-specialty-stash'
    start(sid)
    resp1, done1, _ = step(sid, 'باطنية يوم الثلاثاء الساعة 9 صباحاً')
    assert done1 is False
    assert _SESSIONS[sid].get('pending_trigger_text') is not None

    resp2, done2, _ = step(sid, 'احمد')
    assert done2 is False
    assert 'رقم جوالك' in resp2
    assert _SESSIONS[sid]['preferred_day'] == 'الثلاثاء'
    assert _SESSIONS[sid]['preferred_time'].startswith('9 صباح')
    _SESSIONS.pop(sid, None)


def test_specialty_with_no_bundled_day_still_asks_for_doctor_then_day_separately():
    # Control: no day/time present at all -- must behave exactly as before
    # this fix, no pending_trigger_text stashed.
    sid = 'test-tier3-specialty-no-stash'
    start(sid)
    resp, done, _ = step(sid, 'باطنية')
    assert done is False
    assert _SESSIONS[sid].get('pending_trigger_text') is None
    resp2, done2, _ = step(sid, 'احمد')
    assert 'اليوم المفضل' in resp2
    assert _SESSIONS[sid]['state'] == 'await_day'
    _SESSIONS.pop(sid, None)
    _SESSIONS.pop(sid, None)


# Found live (2026-10-20, free-text exploration): step()'s cancel check
# matched "لا أريد" as a bare substring anywhere in the message, so a
# perfectly natural correction ("لا أريد الاثنين، ابغى يوم الاربعاء" --
# reject one day, name another) silently discarded the real "ابغى يوم
# الاربعاء" redirect and cancelled the ENTIRE booking, losing the
# specialty/doctor already chosen. عظام has one active doctor (د. محمد
# العمري, works الاثنين، الأربعاء) -- auto-selected on the specialty step.
def test_day_rejection_with_redirect_does_not_cancel_booking():
    sid = 'test-redirect-day-1'
    start(sid)
    step(sid, 'عظام')  # auto-selects, asks for day
    resp, done, _ = step(sid, 'لا أريد الاثنين، ابغى يوم الاربعاء')
    assert done is False
    assert 'تم إلغاء' not in resp
    assert 'الوقت المناسب' in resp  # Wednesday accepted, now asks for time
    assert _SESSIONS[sid]['state'] == 'await_time'
    assert _SESSIONS[sid]['preferred_day'] == 'الأربعاء'  # the WANTED day, not the rejected one
    _SESSIONS.pop(sid, None)


def test_day_rejection_with_redirect_to_unavailable_day_still_rejects():
    # The redirect ("السبت") must still go through the normal _has_day
    # validation -- redirect detection isn't a bypass of it.
    sid = 'test-redirect-day-2'
    start(sid)
    step(sid, 'عظام')
    resp, done, _ = step(sid, 'لا أريد الاثنين، ابغى يوم السبت')  # doctor doesn't work Saturday
    assert done is False
    assert 'غير متاح' in resp
    assert _SESSIONS[sid]['state'] == 'await_day'
    _SESSIONS.pop(sid, None)


def test_genuine_cancel_with_no_redirect_still_cancels():
    # No desire word anywhere after the cancel phrase -- must still be a
    # real cancellation, same as before this fix.
    sid = 'test-redirect-day-3'
    start(sid)
    step(sid, 'عظام')
    resp, done, _ = step(sid, 'لا أريد المتابعة')
    assert done is True
    assert 'تم إلغاء' in resp
    assert sid not in _SESSIONS


def test_explicit_cancel_word_without_redirect_still_cancels():
    sid = 'test-redirect-day-4'
    start(sid)
    step(sid, 'عظام')
    resp, done, _ = step(sid, 'إلغاء')
    assert done is True
    assert 'تم إلغاء' in resp
    assert sid not in _SESSIONS


# Found live (2026-10-20, multi-slot audit): _redirect_remainder() was only
# ever wired into await_day above -- await_specialty/await_doctor/
# await_time still matched against the raw, un-narrowed message, so a
# "reject X, want Y" sentence silently booked the REJECTED value instead
# of the requested one. Confirmed live all three ways, one of them (time)
# all the way to a real completed booking row -- the highest-severity
# finding of the audit. Same fix, same helper, as the day case above.
def test_specialty_rejection_with_redirect_selects_the_wanted_specialty():
    sid = 'test-redirect-specialty-1'
    start(sid)
    resp, done, _ = step(sid, 'لا اريد قلب ابغى عظام')
    assert done is False
    assert _SESSIONS[sid]['specialty'] == 'عظام وعمود فقري'  # wanted, not قلبية وصدرية (rejected)
    _SESSIONS.pop(sid, None)


def test_doctor_rejection_with_redirect_selects_the_wanted_doctor():
    sid = 'test-redirect-doctor-1'
    start(sid, trigger_text='ابغى احجز عند دكتور باطنية')  # 2 active doctors
    resp, done, _ = step(sid, 'لا اريد احمد ابغى سلطان')
    assert done is False
    assert _SESSIONS[sid]['doctor']['Doctor_Name'] == 'د. سلطان القرني'  # wanted, not د. أحمد (rejected)
    _SESSIONS.pop(sid, None)


def test_time_rejection_with_redirect_books_the_wanted_time():
    sid = 'test-redirect-time-1'
    start(sid, trigger_text='ابغى احجز عند دكتور عظام')  # auto-selects single doctor
    step(sid, 'الاثنين')
    resp, done, _ = step(sid, 'لا أريد الساعة 11 صباحاً، ابغى الساعة 2 ظهراً')
    assert done is False
    assert _SESSIONS[sid]['preferred_time'] == '2 ظهرا'  # wanted, not 11 صباحا (rejected)
    _SESSIONS.pop(sid, None)


# Found live (2026-10-20, dialogue-flow research pass): correcting a
# one-step mistake used to mean either a same-turn reject-and-redirect
# within the CURRENT slot, or cancelling the entire booking and starting
# over from await_specialty -- there was no way to just back up one step.
# "رجوع" now does that here (unlike every other flow in this project,
# where it still means a full cancel -- a deliberate, documented
# exception for this one flow, which has by far the most steps).
def test_go_back_steps_through_every_state_in_sequence():
    sid = 'test-go-back-chain'
    start(sid)
    step(sid, 'باطنية')              # -> await_doctor
    step(sid, 'سلطان')               # -> await_day
    step(sid, 'الاثنين')             # -> await_time
    step(sid, '11 صباحا')            # -> await_phone
    assert _SESSIONS[sid]['state'] == 'await_phone'

    resp1, done1, _ = step(sid, 'رجوع')
    assert done1 is False
    assert _SESSIONS[sid]['state'] == 'await_time'
    assert 'preferred_time' not in _SESSIONS[sid]

    resp2, done2, _ = step(sid, 'رجوع')
    assert _SESSIONS[sid]['state'] == 'await_day'
    assert 'preferred_day' not in _SESSIONS[sid]

    resp3, done3, _ = step(sid, 'رجوع')
    assert _SESSIONS[sid]['state'] == 'await_doctor'
    assert 'الأطباء المتاحون في باطنية' in resp3

    resp4, done4, _ = step(sid, 'رجوع')
    assert _SESSIONS[sid]['state'] == 'await_specialty'
    assert 'التخصصات المتاحة' in resp4
    _SESSIONS.pop(sid, None)


def test_go_back_then_picking_a_different_doctor_works_normally():
    sid = 'test-go-back-reselect'
    start(sid)
    step(sid, 'باطنية')
    step(sid, 'سلطان')  # -> await_day, doctor = د. سلطان القرني
    step(sid, 'رجوع')   # -> await_doctor
    resp, done, _ = step(sid, 'احمد')  # pick a DIFFERENT doctor this time
    assert done is False
    assert _SESSIONS[sid]['doctor']['Doctor_Name'] == 'د. أحمد الشمري'
    assert _SESSIONS[sid]['state'] == 'await_day'
    _SESSIONS.pop(sid, None)


def test_go_back_at_the_first_step_has_no_earlier_state_to_return_to():
    # await_specialty has no mapped previous state -- _go_back_one_step()
    # returns None, so this falls through to normal specialty matching,
    # which doesn't recognize "رجوع" as a specialty and just re-prompts
    # the same as any other unrecognized reply would (not a crash, not a
    # silent no-op).
    sid = 'test-go-back-first-step'
    start(sid)
    resp, done, _ = step(sid, 'رجوع')
    assert done is False
    assert 'لم أتعرف على التخصص' in resp
    assert _SESSIONS[sid]['state'] == 'await_specialty'
    _SESSIONS.pop(sid, None)


# Found live (2026-10-20): a specialty with exactly one active doctor still
# made the patient pick that one doctor from a literal one-item list — no
# real choice to make. عظام has exactly one (د. محمد العمري, الاثنين،
# الأربعاء | 10:00 ص — 4:00 م); now auto-selected the moment the specialty
# resolves, same as a specialty+doctor(+day/time) bundle already was.
def test_single_doctor_specialty_auto_selects_no_doctor_prompt():
    sid = 'test-single-doctor-1'
    start(sid)
    resp, done, _ = step(sid, 'عظام')
    assert done is False
    assert 'اخترت د. محمد العمري' in resp
    assert 'اختر الطبيب' not in resp
    assert _SESSIONS[sid]['state'] == 'await_day'
    _SESSIONS.pop(sid, None)


def test_single_doctor_specialty_message_naming_no_doctor_still_resolves():
    # The exact live-reported case: a message with no doctor name at all
    # (there's only ever one, nothing to name) sent while the session was
    # still mid-resolution must never bounce with "لم أتعرف على الطبيب" —
    # it implicitly means the one doctor that already exists.
    sid = 'test-single-doctor-2'
    start(sid)
    resp, done, _ = step(sid, 'عيون')
    assert 'اخترت د. ريم العتيبي' in resp
    resp, done, _ = step(sid, 'ابي الساعه ١١ يوم الاحد')
    assert done is False
    assert 'لم أتعرف على الطبيب' not in resp
    assert 'رقم جوالك' in resp
    assert _SESSIONS[sid]['state'] == 'await_phone'
    _SESSIONS.pop(sid, None)


# Found live (2026-10-19): a message naming BOTH the specialty AND a
# specific doctor by name in the same turn ("دكتور سلطان القرني باطنية")
# had the doctor silently discarded at await_specialty — the bot listed
# every doctor in باطنية and asked again, as if the patient hadn't already
# named exactly which one they wanted. باطنية has 2 doctors in the seed
# data (أحمد الشمري، سلطان القرني), so this is a genuine ambiguity the old
# code failed to resolve, not a case with only one possible doctor anyway.
def test_combined_specialty_and_doctor_answer_skips_straight_to_day_step():
    sid = 'test-combined-specialty-doctor-1'
    start(sid)
    resp, done, _ = step(sid, 'دكتور سلطان القرني باطنية')
    assert done is False
    assert 'اخترت د. سلطان القرني' in resp
    assert 'اختر الطبيب' not in resp  # never asked to pick a doctor from the list
    assert _SESSIONS[sid]['state'] == 'await_day'
    assert _SESSIONS[sid]['doctor']['Doctor_Name'] == 'د. سلطان القرني'
    _SESSIONS.pop(sid, None)


def test_combined_specialty_doctor_day_and_time_answer_skips_to_phone_step():
    sid = 'test-combined-specialty-doctor-2'
    start(sid)
    resp, done, _ = step(sid, 'دكتور سلطان القرني باطنية يوم الاثنين الساعة 11 صباحاً')
    assert done is False
    assert 'رقم جوالك' in resp
    assert _SESSIONS[sid]['state'] == 'await_phone'
    assert _SESSIONS[sid]['doctor']['Doctor_Name'] == 'د. سلطان القرني'
    assert _SESSIONS[sid]['preferred_day'] == 'الاثنين'
    _SESSIONS.pop(sid, None)


def test_bare_specialty_index_is_not_misread_as_a_doctor_index():
    # Regression guard for the fix above: a bare numeric specialty answer
    # ("4") must never be reinterpreted by _match_doctor() as "doctor #4"
    # in the resulting doctor list -- the digit means ONLY "specialty #N"
    # here, there is no doctor bundled in a bare index reply.
    sid = 'test-combined-specialty-doctor-3'
    start(sid)
    from chatbot.booking_flow import _SESSIONS as sessions_ref
    specialties = sessions_ref[sid]['specialties']
    idx = specialties.index('باطنية') + 1
    resp, done, _ = step(sid, str(idx))
    assert done is False
    assert 'اختر الطبيب' in resp  # still asks to pick a doctor -- nothing pre-selected
    assert _SESSIONS[sid]['state'] == 'await_doctor'
    assert 'doctor' not in _SESSIONS[sid]
    _SESSIONS.pop(sid, None)


# Found live (2026-10-19): the booking TRIGGER message itself (the free
# text that started the flow, e.g. from Tier 0's book_appointment match) can
# bundle a specialty, a specific doctor, and a day/time all together -- only
# the specialty was ever pulled out of it in start(), discarding the rest
# and still asking "اختر الطبيب" for a doctor the patient already named.
def test_trigger_text_with_doctor_name_skips_straight_to_day_step():
    sid = 'test-trigger-doctor-1'
    _SESSIONS.pop(sid, None)
    resp = start(sid, trigger_text='ابغى احجز عند دكتور سلطان القرني باطنية')
    assert 'اخترت د. سلطان القرني' in resp
    assert 'اختر الطبيب' not in resp
    assert _SESSIONS[sid]['state'] == 'await_day'
    assert _SESSIONS[sid]['doctor']['Doctor_Name'] == 'د. سلطان القرني'
    _SESSIONS.pop(sid, None)


def test_trigger_text_with_doctor_day_and_time_skips_straight_to_phone_step():
    sid = 'test-trigger-doctor-2'
    _SESSIONS.pop(sid, None)
    resp = start(sid, trigger_text='ابغى احجز عند دكتور سلطان القرني باطنية يوم الاثنين الساعة 11 صباحاً')
    assert 'رقم جوالك' in resp
    assert _SESSIONS[sid]['state'] == 'await_phone'
    assert _SESSIONS[sid]['doctor']['Doctor_Name'] == 'د. سلطان القرني'
    assert _SESSIONS[sid]['preferred_day'] == 'الاثنين'
    _SESSIONS.pop(sid, None)


def test_trigger_text_with_specialty_only_still_asks_for_doctor():
    # No doctor named in the trigger -- must behave exactly as before.
    sid = 'test-trigger-doctor-3'
    _SESSIONS.pop(sid, None)
    resp = start(sid, trigger_text='ابغى احجز عند دكتور باطنية')
    assert 'اختر الطبيب' in resp
    assert _SESSIONS[sid]['state'] == 'await_doctor'
    assert 'doctor' not in _SESSIONS[sid]
    _SESSIONS.pop(sid, None)


def test_full_booking_flow_records_patient_id_when_authenticated():
    # PLAN_2026-09-22.md item 6, soft-link approach: an authenticated chat
    # session's patient_id rides through every state transition (including
    # the one non-spread transition after picking a specialty) and lands on
    # the saved chatbot_booking row, with zero change to the flow itself.
    _cleanup_slot_test_bookings()
    sid = 'test-patient-id-link'
    start(sid, patient_id=4242)
    step(sid, 'عظام')
    step(sid, 'الأربعاء')  # doctor 3 also works Wednesday — see test_await_day_rejects above
    step(sid, '11:00 صباحاً')  # within doctor 3's 10:00 ص — 4:00 م hours
    resp, done, booking = step(sid, '0599991005')
    assert done is True
    assert booking is not None

    row = get_db().execute(
        "SELECT patient_id FROM chatbot_booking WHERE patient_phone = '0599991005'"
    ).fetchone()
    assert row['patient_id'] == 4242
    _cleanup_slot_test_bookings()


def test_anonymous_booking_leaves_patient_id_null():
    _cleanup_slot_test_bookings()
    sid = 'test-patient-id-anon'
    start(sid)  # no patient_id -> None throughout
    step(sid, 'عظام')
    step(sid, 'الأربعاء')
    step(sid, '11:00 صباحاً')  # within doctor 3's 10:00 ص — 4:00 م hours
    resp, done, booking = step(sid, '0599991006')
    assert done is True

    row = get_db().execute(
        "SELECT patient_id FROM chatbot_booking WHERE patient_phone = '0599991006'"
    ).fetchone()
    assert row['patient_id'] is None
    _cleanup_slot_test_bookings()


def test_start_with_preferred_specialty_skips_to_doctor_list():
    # triage_flow.py's booking handoff — a valid, bookable specialty with
    # more than one doctor jumps straight past specialty selection into the
    # doctor list. باطنية has two active doctors.
    sid = 'test-preferred-specialty'
    resp = start(sid, preferred_specialty='باطنية')
    assert 'الأطباء المتاحون' in resp
    assert 'باطنية' in resp
    session = _SESSIONS.get(sid)
    assert session['state'] == 'await_doctor'
    assert session['specialty'] == 'باطنية'
    _SESSIONS.pop(sid, None)


def test_start_with_preferred_specialty_single_doctor_auto_selects():
    # Same triage handoff, but for a specialty with exactly one active
    # doctor — skips the doctor list entirely, same shortcut as the
    # free-text specialty-answer path below.
    sid = 'test-preferred-specialty-single'
    resp = start(sid, preferred_specialty='عظام وعمود فقري')
    assert 'اخترت د. محمد العمري' in resp
    assert 'اختر الطبيب' not in resp
    session = _SESSIONS.get(sid)
    assert session['state'] == 'await_day'
    _SESSIONS.pop(sid, None)


def test_start_with_unknown_preferred_specialty_falls_back_to_full_list():
    sid = 'test-preferred-specialty-unknown'
    resp = start(sid, preferred_specialty='تخصص غير موجود أصلاً')
    assert 'التخصصات المتاحة' in resp
    session = _SESSIONS.get(sid)
    assert session['state'] == 'await_specialty'
    _SESSIONS.pop(sid, None)


def _slot_session(doctor_id, doctor_name, preferred_date, preferred_time, phone):
    return {
        'doctor': {'Doctor_ID': doctor_id, 'Doctor_Name': doctor_name},
        'specialty': 'عظام وعمود فقري',
        'preferred_date': preferred_date,
        'preferred_day': 'الاثنين',
        'preferred_time': preferred_time,
        'patient_name': None,
        'patient_phone': phone,
    }


def test_save_booking_raises_slot_taken_on_duplicate():
    _ensure_table()
    _cleanup_slot_test_bookings()
    session = _slot_session(3, 'د. محمد العمري', '2099-01-05', '11:59 مساء', '0599991001')

    _save_booking(session)
    with pytest.raises(SlotTakenError):
        _save_booking({**session, 'patient_phone': '0599991002'})

    _cleanup_slot_test_bookings()


def test_concurrent_sessions_second_gets_alternative_not_duplicate():
    # Simulates the real TOCTOU gap: both sessions pass the await_time
    # pre-check (neither has inserted yet), then the first to reach
    # await_phone wins the slot and the second hits the unique-index
    # conflict instead of silently double-booking.
    _cleanup_slot_test_bookings()
    sid_a, sid_b = 'test-race-a', 'test-race-b'
    start(sid_a)
    start(sid_b)
    step(sid_a, 'عظام')
    step(sid_b, 'عظام')
    step(sid_a, '1')
    step(sid_b, '1')
    step(sid_a, 'الاثنين')
    step(sid_b, 'الاثنين')
    step(sid_a, '11:59 صباحاً')  # within doctor 3's 10:00 ص — 4:00 م hours
    step(sid_b, '11:59 صباحاً')  # both now sitting in await_phone for the same slot

    resp_a, done_a, booking_a = step(sid_a, '0599991003')
    assert done_a is True
    assert 'رقم الطلب' in resp_a  # first one through gets a real confirmation
    assert booking_a is not None
    assert booking_a['doctor_name'] == 'د. محمد العمري'

    resp_b, done_b, booking_b = step(sid_b, '0599991004')
    assert done_b is True
    assert 'رقم الطلب' not in resp_b  # second must NOT get a duplicate confirmation
    assert 'حجز في هذا الوقت' in resp_b
    assert booking_b is None

    _SESSIONS.pop(sid_a, None)
    _SESSIONS.pop(sid_b, None)
    _cleanup_slot_test_bookings()


def _make_booking(sid, phone, doctor_query='عظام', day='الأربعاء', time='11:00 صباحاً'):
    """Fast setup helper for the cancellation tests below — books د. محمد
    العمري (عظام وعمود فقري), who works الاثنين، الأربعاء per the seed data."""
    start(sid)
    step(sid, doctor_query)
    step(sid, '1')
    step(sid, day)
    resp, done, booking = step(sid, time)
    _, _, saved = step(sid, phone)
    return saved


def test_cancel_flow_single_booking_cancels_without_asking_which():
    _cleanup_slot_test_bookings()
    phone = '0599991007'
    _make_booking('test-cancel-setup-1', phone)

    sid = 'test-cancel-single'
    prompt = start_cancel(sid)
    assert 'رقم جوالك' in prompt

    resp, done = cancel_step(sid, phone)
    assert done is True
    assert 'تم إلغاء' in resp

    row = get_db().execute(
        "SELECT status FROM chatbot_booking WHERE patient_phone = ?", (phone,)
    ).fetchone()
    assert row['status'] == 'ملغي'
    _cleanup_slot_test_bookings()


def test_cancel_flow_multiple_bookings_asks_which_by_booking_code():
    _cleanup_slot_test_bookings()
    phone = '0599991008'
    b1 = _make_booking('test-cancel-setup-2a', phone, day='الاثنين')
    b2 = _make_booking('test-cancel-setup-2b', phone, day='الأربعاء')

    sid = 'test-cancel-multi'
    start_cancel(sid)
    resp, done = cancel_step(sid, phone)
    assert done is False
    assert b1['booking_code'] in resp
    assert b2['booking_code'] in resp

    resp2, done2 = cancel_step(sid, b1['booking_code'])
    assert done2 is True
    assert 'تم إلغاء' in resp2

    rows = {
        r['booking_code']: r['status'] for r in get_db().execute(
            "SELECT booking_code, status FROM chatbot_booking WHERE patient_phone = ?", (phone,)
        ).fetchall()
    }
    assert rows[b1['booking_code']] == 'ملغي'
    assert rows[b2['booking_code']] == 'معلق'  # untouched
    _cleanup_slot_test_bookings()


def test_cancel_then_rebook_same_slot_succeeds():
    # The actual bug this flow was built to fix: a cancelled booking's slot
    # must become bookable again, not stay permanently blocked.
    _cleanup_slot_test_bookings()
    phone_a, phone_b = '0599991009', '0599991010'
    _make_booking('test-cancel-rebook-a', phone_a, day='الاثنين', time='3:00 م')

    sid = 'test-cancel-rebook-cancel'
    start_cancel(sid)
    resp, done = cancel_step(sid, phone_a)
    assert done is True
    assert 'تم إلغاء' in resp

    saved = _make_booking('test-cancel-rebook-b', phone_b, day='الاثنين', time='3:00 م')
    assert saved is not None  # the identical slot is bookable again
    _cleanup_slot_test_bookings()


def test_cancel_flow_unrecognized_booking_code_reprompts():
    _cleanup_slot_test_bookings()
    phone = '0599991011'
    b1 = _make_booking('test-cancel-setup-3a', phone, day='الاثنين')
    b2 = _make_booking('test-cancel-setup-3b', phone, day='الأربعاء')

    sid = 'test-cancel-bad-code'
    start_cancel(sid)
    cancel_step(sid, phone)
    resp, done = cancel_step(sid, '00000')
    assert done is False
    assert 'لم أتعرف' in resp

    # session is still open -- a correct code now still works
    resp2, done2 = cancel_step(sid, b1['booking_code'])
    assert done2 is True
    _cleanup_slot_test_bookings()


# Found live (2026-10-20, typing-driven QA sweep): bundling the remembered
# booking_code with the phone number again in the same message ("رقم حجزي
# 13438 وجوالي 0599991030" -- a plausible reply, since the bot just showed
# the patient this exact phone number one turn ago) merged both into one
# digit string, matching no real candidate even though the code itself was
# given correctly.
def test_cancel_flow_bundled_code_and_phone_still_matches():
    _cleanup_slot_test_bookings()
    phone = '0599991030'
    b1 = _make_booking('test-cancel-bundle-1a', phone, day='الاثنين')
    b2 = _make_booking('test-cancel-bundle-1b', phone, day='الأربعاء')

    sid = 'test-cancel-bundle'
    start_cancel(sid)
    cancel_step(sid, phone)
    resp, done = cancel_step(sid, f"رقم حجزي {b1['booking_code']} وجوالي {phone}")
    assert done is True
    assert 'تم إلغاء' in resp

    rows = {
        r['booking_code']: r['status'] for r in get_db().execute(
            "SELECT booking_code, status FROM chatbot_booking WHERE patient_phone = ?", (phone,)
        ).fetchall()
    }
    assert rows[b1['booking_code']] == 'ملغي'
    assert rows[b2['booking_code']] == 'معلق'  # untouched
    _cleanup_slot_test_bookings()


def test_lookup_flow_returns_bookings_for_phone():
    _cleanup_slot_test_bookings()
    phone = '0599991012'
    _make_booking('test-lookup-setup-1', phone)

    sid = 'test-lookup-basic'
    prompt = start_lookup(sid)
    assert 'رقم جوالك' in prompt

    resp, done = lookup_step(sid, phone)
    assert done is True
    assert 'حجوزاتك المسجلة' in resp
    _cleanup_slot_test_bookings()


def test_lookup_flow_no_bookings_still_ends_gracefully():
    sid = 'test-lookup-empty'
    start_lookup(sid)
    resp, done = lookup_step(sid, '0599999999')
    assert done is True
    assert 'لا توجد حجوزات' in resp
    assert is_lookup_active(sid) is False


# Found live (2026-10-16, QA sweep): this used to pop the lookup session
# unconditionally before even validating the phone, so an invalid format
# silently ended the flow — a retyped, perfectly valid phone right after was
# treated as a brand-new flow-less message instead of the retry the user
# clearly intended.
def test_lookup_flow_invalid_phone_reprompts_without_ending_session():
    _cleanup_slot_test_bookings()
    phone = '0599991013'
    _make_booking('test-lookup-setup-2', phone)

    sid = 'test-lookup-retry'
    start_lookup(sid)
    resp, done = lookup_step(sid, '12345')
    assert done is False
    assert 'رقم الجوال غير صحيح' in resp
    assert is_lookup_active(sid) is True

    # the session is still open -- a correct phone now still works
    resp2, done2 = lookup_step(sid, phone)
    assert done2 is True
    assert 'حجوزاتك المسجلة' in resp2
    assert is_lookup_active(sid) is False
    _cleanup_slot_test_bookings()


# Found live (2026-10-20, dialogue-flow research pass): this was the one
# multi-turn flow in the whole codebase with no escape hatch at all --
# every other flow's step() checks _is_cancel() before anything else, but
# this one went straight to phone validation.
def test_lookup_flow_can_be_cancelled():
    sid = 'test-lookup-cancel'
    start_lookup(sid)
    resp, done = lookup_step(sid, 'إلغاء')
    assert done is True
    assert 'تم إلغاء' in resp
    assert is_lookup_active(sid) is False


# Found live (2026-10-20, typing-driven QA sweep): the phone-collecting step
# handed the ENTIRE message to normalize_phone(), which strips all
# non-digits and concatenates every digit run it finds -- bundling the phone
# with a remembered booking_code ("رقم جوالي 0599991031 ورقم حجزي 04213" --
# plausible, since the bot shows the patient their code at booking-
# confirmation time) merged both into one garbage digit string and got
# rejected as an invalid phone, even though the phone itself was valid.
def test_lookup_flow_bundled_phone_and_code_still_resolves():
    _cleanup_slot_test_bookings()
    phone = '0599991031'
    booking = _make_booking('test-lookup-bundle-1', phone)

    sid = 'test-lookup-bundle'
    start_lookup(sid)
    resp, done = lookup_step(sid, f"رقم جوالي {phone} ورقم حجزي {booking['booking_code']}")
    assert done is True
    assert 'حجوزاتك المسجلة' in resp
    assert booking['booking_code'] in resp
    _cleanup_slot_test_bookings()


# Found live (2026-10-16, real-data QA sweep): a 6th+ booking/pending-
# cancellation under one phone was silently excluded by a bare LIMIT 5 — the
# header still claimed an exact, now-wrong total ("حجوزاتك المسجلة (5)"),
# and in cancel's case the hidden booking was completely unreachable even by
# typing its real booking_code. Six different specialties/doctors used (not
# the same doctor repeated) so none of these collide on doctor/day/time —
# each (specialty, day, time) pair is a day that doctor actually works.
_SIX_BOOKINGS = [
    ('أطفال', 'الأحد', '9:00 ص'),
    ('أعصاب', 'الاثنين', '10:00 ص'),
    ('عيون', 'الأحد', '8:00 ص'),
    ('قلبية وصدرية', 'الأحد', '9:00 ص'),
    ('جلدية وتجميل', 'الثلاثاء', '10:00 ص'),
    ('مسالك بولية', 'الاثنين', '10:00 ص'),
]


_SIX_DOCTOR_NAMES = [
    'د. نورة الحارثي', 'د. تركي الرشيدي', 'د. ريم العتيبي',
    'د. خالد السالم', 'د. فاطمة الدوسري', 'د. يوسف الغامدي',
]


def _make_six_bookings(phone):
    # These doctors' common round-hour slots ("9:00 ص" etc.) may already be
    # taken by other tests/manual runs earlier in the same dev DB — clear
    # any of THEIR existing bookings first so this helper is deterministic
    # regardless of what else has run before it.
    db = get_db()
    placeholders = ','.join('?' * len(_SIX_DOCTOR_NAMES))
    db.execute(f"DELETE FROM chatbot_booking WHERE doctor_name IN ({placeholders})", _SIX_DOCTOR_NAMES)
    db.commit()

    created = []
    for i, (specialty, day, time) in enumerate(_SIX_BOOKINGS):
        sid = f'test-many-bookings-{i}'
        start(sid)
        step(sid, specialty)
        step(sid, '1')
        step(sid, day)
        step(sid, time)
        _, _, saved = step(sid, phone)
        created.append(saved)
    return created


def test_lookup_flow_shows_more_than_old_five_cap():
    phone = '0599991020'
    get_db().execute("DELETE FROM chatbot_booking WHERE patient_phone = ?", (phone,))
    get_db().commit()
    _make_six_bookings(phone)

    sid = 'test-lookup-six'
    start_lookup(sid)
    resp, done = lookup_step(sid, phone)
    assert done is True
    assert 'حجوزاتك المسجلة (6)' in resp
    get_db().execute("DELETE FROM chatbot_booking WHERE patient_phone = ?", (phone,))
    get_db().commit()


def test_cancel_flow_sixth_booking_is_reachable():
    phone = '0599991021'
    get_db().execute("DELETE FROM chatbot_booking WHERE patient_phone = ?", (phone,))
    get_db().commit()
    created = _make_six_bookings(phone)
    assert len(created) == 6

    sid = 'test-cancel-six'
    start_cancel(sid)
    resp, done = cancel_step(sid, phone)
    assert done is False
    assert 'لديك 6 حجوزات' in resp
    # the 6th booking's real code must now actually be listed and cancellable
    sixth_code = created[-1]['booking_code']
    assert sixth_code in resp
    resp2, done2 = cancel_step(sid, sixth_code)
    assert done2 is True
    assert 'تم إلغاء' in resp2
    get_db().execute("DELETE FROM chatbot_booking WHERE patient_phone = ?", (phone,))
    get_db().commit()


def test_equivalent_time_spellings_collide_as_one_slot():
    # Found live (2026-10-15, data-integrity subagent review): "11 صباحا",
    # "11:00 ص", and the Arabic-Indic "١١:٠٠ ص" all mean the identical real
    # clock time but used to be stored/compared as three different raw
    # strings — all three could independently book the same doctor/date,
    # a real double-booking no layer caught. preferred_time_key fixes this
    # at the comparison layer (db.py's idx_booking_slot + this check).
    _cleanup_slot_test_bookings()
    sid_a, sid_b = 'test-time-equiv-a', 'test-time-equiv-b'
    start(sid_a)
    start(sid_b)
    step(sid_a, 'عظام')
    step(sid_b, 'عظام')
    step(sid_a, '1')
    step(sid_b, '1')
    step(sid_a, 'الاثنين')
    step(sid_b, 'الاثنين')
    step(sid_a, '11:00 صباحاً')  # first spelling
    step(sid_b, '١١:٠٠ ص')       # Arabic-Indic digits, same real time

    resp_a, done_a, booking_a = step(sid_a, '0599991012')
    assert done_a is True
    assert booking_a is not None

    resp_b, done_b, booking_b = step(sid_b, '0599991013')
    assert done_b is True
    assert booking_b is None  # must be treated as the same slot, not a new one
    assert 'حجز في هذا الوقت' in resp_b

    _SESSIONS.pop(sid_a, None)
    _SESSIONS.pop(sid_b, None)
    _cleanup_slot_test_bookings()


def test_booking_code_exhaustion_degrades_gracefully():
    # Found live (2026-10-15, data-integrity subagent review): exhausting
    # _generate_booking_code()'s 20-try retry used to raise a bare
    # RuntimeError, uncaught all the way up to api/app.py -- a raw 500
    # instead of a graceful Arabic error. Mocks random.randint so every one
    # of the 20 tries collides against a single pre-seeded code; real
    # exhaustion (nearly all of a 100,000-value space taken) is impractical
    # to set up directly in a test.
    _ensure_table()
    db = get_db()
    db.execute("DELETE FROM chatbot_booking WHERE booking_code = '11111'")
    db.execute("INSERT INTO chatbot_booking (booking_code) VALUES ('11111')")
    db.commit()

    sid = 'test-code-exhaustion'
    start(sid)
    step(sid, 'عظام')
    step(sid, 'الأربعاء')
    step(sid, '1:30 م')

    with patch('chatbot.booking_flow.random.randint', return_value=11111):
        resp, done, booking = step(sid, '0599991099')
    assert done is True
    assert booking is None
    assert 'خطأ تقني' in resp
    assert '920000000' in resp

    db.execute("DELETE FROM chatbot_booking WHERE booking_code = '11111'")
    db.commit()
    _cleanup_slot_test_bookings()


def test_await_time_rejects_hour_wraparound_garbage():
    # Found live (2026-10-15, adversarial-input subagent review): "25:00 م"
    # used to silently wrap via `% 24` into a plausible-looking 13:00,
    # treating obvious garbage as a real, validated time.
    sid = 'test-time-bounds-1'
    start(sid)
    step(sid, 'عظام')
    step(sid, 'الاثنين')
    resp, done, _ = step(sid, '25:00 م')
    assert done is False
    assert 'لم أفهم الوقت' in resp
    assert _SESSIONS[sid]['state'] == 'await_time'
    _SESSIONS.pop(sid, None)


def test_await_time_rejects_minute_out_of_range():
    sid = 'test-time-bounds-2'
    start(sid)
    step(sid, 'عظام')
    step(sid, 'الاثنين')
    resp, done, _ = step(sid, '1:99 م')
    assert done is False
    assert 'لم أفهم الوقت' in resp
    assert _SESSIONS[sid]['state'] == 'await_time'
    _SESSIONS.pop(sid, None)


def test_await_time_still_accepts_valid_24h_style_time():
    # Guards against the bounds check being too aggressive -- "14:00" with
    # no ص/م marker is a legitimate 24h-style answer (2pm) and must still work.
    sid = 'test-time-bounds-3'
    start(sid)
    step(sid, 'عظام')
    resp, done, _ = step(sid, 'الاربعاء')
    assert done is False
    resp, done, _ = step(sid, '14:00')
    assert done is False
    assert 'الوقت المناسب' not in resp  # advanced past await_time to await_phone
    assert 'رقم جوالك' in resp
    _SESSIONS.pop(sid, None)


# Found live (2026-10-19): await_time used to validate AND STORE the
# entire raw message as preferred_time, unlike await_day/await_doctor's own
# bundled-time extraction, which already narrows via _extract_time_phrase()
# because a bare 'م' anywhere in trailing text forces a false PM reading.
# "10 ورقم جوالي 0501234567" (10, no AM/PM word, phone bundled in the same
# message) has a bare 'م' inside "رقم" -- on the old code this silently
# misparsed as 22:00 (10pm), which is out of عظام's 10ص-4م hours and would
# have wrongly rejected a perfectly valid "10 AM" answer.
def test_await_time_bundled_phone_bare_meem_does_not_force_false_pm():
    _cleanup_slot_test_bookings()  # in case a prior run of this exact test left its slot taken
    sid = 'test-time-bundle-1'
    start(sid)
    step(sid, 'عظام')
    step(sid, 'الاثنين')
    resp, done, booking = step(sid, '10 ورقم جوالي 0599991050')
    assert done is True
    assert booking is not None
    assert booking['time_label'] == '10'  # clean -- not the bare م misparsed to PM, not the raw string with the phone glued on
    assert booking['phone'] == '0599991050'
    assert 'رقم جوالك' not in resp  # never asked for the phone separately
    _cleanup_slot_test_bookings()


def test_await_time_with_trailing_non_phone_text_still_asks_for_phone():
    # No phone bundled -- must still ask separately, and the STORED time
    # must be the clean extracted phrase, not the full raw string with the
    # trailing pleasantry glued on.
    sid = 'test-time-bundle-2'
    start(sid)
    step(sid, 'عظام')
    step(sid, 'الاربعاء')
    resp, done, _ = step(sid, '11 صباحاً شكراً')
    assert done is False
    assert 'رقم جوالك' in resp
    assert _SESSIONS[sid]['state'] == 'await_phone'
    assert _SESSIONS[sid]['preferred_time'] == '11 صباحا'  # tanween mark not consumed by _TIME_PHRASE_RE -- pre-existing, unrelated to this fix
    _SESSIONS.pop(sid, None)


def test_await_specialty_strips_zero_width_space():
    # Found live (2026-10-15, adversarial-input subagent review): a zero-
    # width space (U+200B) inserted mid-word in an otherwise-correct
    # specialty answer wasn't stripped by _normalize(), which could push
    # the SequenceMatcher ratio below the 0.70 match threshold.
    #
    # قلبية وصدرية has exactly one active doctor, so a correct match now
    # auto-selects straight to a doctor confirmation (2026-10-20) rather
    # than a doctor list — asserted against session state instead of the
    # response text, which no longer names the specialty literally either way.
    sid = 'test-zero-width'
    start(sid)
    resp, done, _ = step(sid, 'قل​ب')  # "قلب" with a ZWSP mid-word
    assert done is False
    assert 'اخترت د. خالد السالم' in resp  # correctly matched قلبية وصدرية
    assert _SESSIONS[sid]['specialty'] == 'قلبية وصدرية'
    _SESSIONS.pop(sid, None)


# Found live (2026-10-16, dialect QA sweep): colloquial specialty phrasing
# ("دكتور قلب", "دكتورة نسائية") resolved fine in the booking TRIGGER
# message but failed at the direct await_specialty answer step — the same
# phrase succeeded or failed purely based on WHEN the patient said it.
#
# Both specialties below have exactly one active doctor, so a correct match
# auto-selects straight to a doctor confirmation (2026-10-20) instead of a
# doctor list naming the specialty — asserted against session state instead.
def test_await_specialty_resolves_colloquial_doctor_phrasing():
    sid = 'test-specialty-colloquial-1'
    start(sid)
    resp, done, _ = step(sid, 'دكتور قلب')
    assert done is False
    assert _SESSIONS[sid]['specialty'] == 'قلبية وصدرية'
    _SESSIONS.pop(sid, None)


def test_await_specialty_resolves_colloquial_womens_phrasing():
    sid = 'test-specialty-colloquial-2'
    start(sid)
    resp, done, _ = step(sid, 'دكتورة نسائية')
    assert done is False
    assert _SESSIONS[sid]['specialty'] == 'نساء وتوليد'
    _SESSIONS.pop(sid, None)


def test_leading_minus_digit_does_not_match_as_index():
    # Found live (2026-10-15, adversarial-input subagent review): \b alone
    # treats "-" as a non-word boundary, so "-1" silently resolved to
    # specialties[0] as if it were a clean "1" -- never a deliberate index.
    sid = 'test-minus-digit'
    start(sid)
    resp, done, _ = step(sid, '-1')
    assert done is False
    # Did NOT silently jump to the first specialty's doctor list
    assert 'الأطباء المتاحون' not in resp
    _SESSIONS.pop(sid, None)


def test_trailing_punctuation_digit_still_matches():
    # Guards against the fix above being too aggressive -- "1." (a natural
    # list-style answer) must still resolve to index 0 (أطفال, which has
    # exactly one active doctor and so auto-selects straight to a doctor
    # confirmation — see the single-doctor tests above).
    sid = 'test-trailing-punct-digit'
    start(sid)
    resp, done, _ = step(sid, '1.')
    assert done is False
    assert 'اخترت د. نورة الحارثي' in resp
    assert _SESSIONS[sid]['specialty'] == 'أطفال'
    _SESSIONS.pop(sid, None)


# Found live (2026-10-16, combined-field QA sweep): a digit coincidentally
# embedded in an unrelated longer message (here, "2" meaning "2pm" inside a
# day+time answer) used to silently resolve to specialty/doctor #2 instead
# of being rejected as not-a-valid-specialty-answer — a wrong, silent
# misroute with zero indication anything went wrong.
def test_digit_embedded_in_unrelated_sentence_does_not_match_as_index():
    sid = 'test-embedded-digit-specialty'
    start(sid)
    resp, done, _ = step(sid, 'الثلاثاء الساعة 2 العصر')
    assert done is False
    # Did NOT silently jump to specialty #2's (أعصاب) doctor list -- just
    # re-prompts with the full list (which naturally still names أعصاب as
    # option #2, that's not the bug; jumping straight to its doctor list is)
    assert 'الأطباء المتاحون' not in resp
    assert 'لم أتعرف على التخصص' in resp
    _SESSIONS.pop(sid, None)


def test_digit_embedded_in_unrelated_sentence_does_not_match_doctor_index():
    sid = 'test-embedded-digit-doctor'
    start(sid)
    step(sid, 'باطنية')  # 2-doctor specialty -- real ambiguity to pick between
    resp, done, _ = step(sid, 'الثلاثاء الساعة 2 العصر')
    assert done is False
    assert 'اخترت' not in resp
    _SESSIONS.pop(sid, None)


def test_phone_upper_bound_rejects_absurdly_long_number():
    sid = 'test-phone-too-long'
    start(sid)
    step(sid, 'عظام')
    step(sid, 'الاثنين')
    step(sid, '10:30 صباحا')
    resp, done, booking = step(sid, '05012345671234567890')
    assert done is False
    assert booking is None
    assert 'رقم جوال صحيح' in resp
    _SESSIONS.pop(sid, None)


# Found live (2026-10-16, dialect QA sweep): _parse_day() did raw,
# un-normalized substring checks — "الاحد" (no hamza, a very common way to
# type it on a phone keyboard) never matched "الأحد"/"أحد", and "باكر"
# (Najdi/Gulf "tomorrow") never matched the 'بكر' substring check at all.
def test_parse_day_no_hamza_sunday_matches_same_as_hamza_spelling():
    assert _parse_day('الاحد') == _parse_day('الأحد')


def test_parse_day_recognizes_bakir_as_tomorrow():
    today = date.today()
    d, label = _parse_day('باكر')
    assert d == (today + timedelta(days=1)).isoformat()
    assert label == 'غداً'


# Found live (same sweep): "بعد بكرة"/"بعد غد" (day after tomorrow) silently
# resolved to tomorrow instead — 'بكر' is a substring of 'بكرة', one full
# day off with no indication to the user.
def test_parse_day_day_after_tomorrow_is_not_silently_tomorrow():
    today = date.today()
    d, label = _parse_day('بعد بكرة')
    assert d == (today + timedelta(days=2)).isoformat()
    d2, label2 = _parse_day('بعد غد')
    assert d2 == (today + timedelta(days=2)).isoformat()


def test_pasted_multiline_day_answer_still_matches():
    # Found live (2026-10-15, adversarial-input subagent review): pasted
    # multi-line text (e.g. a day name on one line, trailing text on the
    # next) used to carry the embedded newline into every comparison as an
    # ordinary character.
    #
    # باطنية (two active doctors) is used here instead of عظام (one doctor,
    # now auto-selected before await_doctor is ever entered) so this still
    # actually exercises the await_doctor digit-index match this test is for.
    sid = 'test-multiline-paste'
    start(sid)
    step(sid, 'باطنية')
    resp, done, _ = step(sid, '1\nشكراً')  # doctor index on its own line
    assert done is False
    assert 'اخترت' in resp
    _SESSIONS.pop(sid, None)


# Found live (2026-10-21, manual Chrome testing by the project owner):
# AraBERT misclassified bare "[desire word] + [specialty]" messages with no
# verb/context -- "ابي الاطفال" -> home_care (clears the gate), and far
# worse, "ابي اعصاب" -> emergency at 0.88 confidence/0.87 margin, triggering
# the real 997 message for a patient who just wanted to ask about
# neurology. detect_bare_specialty_request() is the deterministic pre-
# Tier-2 safety net pipeline.py now checks for this exact narrow shape.
def test_detect_bare_specialty_request_catches_the_reported_regressions():
    specialties = bookable_specialties()
    assert detect_bare_specialty_request('ابي الاطفال', specialties) == 'أطفال'
    assert detect_bare_specialty_request('ابي اعصاب', specialties) == 'أعصاب'
    assert detect_bare_specialty_request('ابي قلب', specialties) == 'قلبية وصدرية'


def test_detect_bare_specialty_request_does_not_catch_longer_or_unrelated_messages():
    specialties = bookable_specialties()
    # Mentions a specialty only in passing while asking something else --
    # must NOT be redirected to a doctor list.
    assert detect_bare_specialty_request('متى يفتح قسم الاطفال', specialties) is None
    assert detect_bare_specialty_request('كم تكلفة الكشف عند دكتور قلب', specialties) is None
    assert detect_bare_specialty_request('ابي احجز موعد عند دكتور قلب اليوم', specialties) is None
    assert detect_bare_specialty_request('عندي ألم شديد بالصدر', specialties) is None
    assert detect_bare_specialty_request('ما هي اعراض الجلطة', specialties) is None


# Found live (2026-10-21, manual Chrome testing by the project owner): a
# natural aside once a doctor is already chosen ("من هي دكتوره نورة
# الحارثي") got silently swallowed by whichever state happened to be
# active -- await_day read it as a failed day answer and returned "لم
# أفهم اليوم", with no way to actually get an answer or recover.
def test_doctor_question_mid_flow_answers_and_preserves_flow_state():
    sid = 'test-doctor-question-mid-flow'
    start(sid)
    step(sid, 'باطنية')
    step(sid, '1')  # pick a doctor, now at await_day with session['doctor'] set
    resp, done, _ = step(sid, 'من هي دكتوره نورة الحارثي')
    assert done is False
    assert 'لم أفهم' not in resp
    assert 'الأيام المتاحة' in resp
    # The flow must still be exactly where it was -- answering the question
    # is not supposed to consume this turn as a (failed) day answer.
    resp2, done2, _ = step(sid, 'الأحد')
    assert done2 is False
    assert 'لم أفهم اليوم' not in resp2
    _SESSIONS.pop(sid, None)


def test_looks_like_doctor_question_rejects_an_ordinary_day_answer():
    # Regression guard: must not misfire on a genuine day/time answer just
    # because it happens to contain unrelated short tokens.
    assert _looks_like_doctor_question('الأحد', 'د. نورة الحارثي') is False
    assert _looks_like_doctor_question('الساعة 10 صباحاً', 'د. نورة الحارثي') is False


# Found live 2026-10-21 (manual Chrome exploratory testing): rejecting the
# current specialty and naming a different one ("لا ابغى الاطفال ابغى
# قلب") at await_day used to fall straight into the generic "لم أفهم
# اليوم" message, with no way to actually switch short of cancelling the
# whole booking and starting over.
def test_specialty_switch_at_await_day_restarts_with_the_new_specialty():
    sid = 'test-specialty-switch-simple'
    start(sid)
    step(sid, 'اطفال')  # single-doctor specialty, auto-selected -> at await_day
    resp, done, _ = step(sid, 'لا ابغى اطفال ابغى قلب')
    assert done is False
    assert 'لم أفهم اليوم' not in resp
    session = _SESSIONS.get(sid)
    assert session['specialty'] == 'قلبية وصدرية'
    assert session['doctor']['Doctor_Name'] == 'د. خالد السالم'
    _SESSIONS.pop(sid, None)


# Found live 2026-10-21 (manual Chrome exploratory testing, a MORE severe
# variant of the one above): a specialty switch placed only in the
# "day-parse failed" branch wasn't enough -- _parse_day() scans the WHOLE
# message for a day name anywhere in it, so bundling a day+time into the
# same switch message ("لا ابغى الاطفال ابغى قلب يوم الاحد الساعة 10")
# successfully parsed "الاحد" as a day and silently proceeded to book
# SUNDAY AT 10 WITH THE ORIGINAL PEDIATRICS DOCTOR -- the explicit "ابغى
# قلب" switch discarded with no visible sign anything went wrong. This is
# the "silently wrong, not just a re-ask" failure class this project
# treats as its worst outcome.
def test_specialty_switch_with_bundled_day_and_time_does_not_silently_keep_the_old_specialty():
    sid = 'test-specialty-switch-bundled'
    start(sid)
    step(sid, 'اطفال')
    resp, done, _ = step(sid, 'لا ابغى الاطفال ابغى قلب يوم الاحد الساعة 10')
    assert done is False
    session = _SESSIONS.get(sid)
    assert session['specialty'] == 'قلبية وصدرية'
    assert session['doctor']['Doctor_Name'] == 'د. خالد السالم'
    # The bundled day+time must also have been extracted via the new
    # specialty's own trigger_text handling -- straight to the phone step,
    # not a second round of day-asking.
    assert session['state'] == 'await_phone'
    assert session['preferred_day'] == 'الأحد'
    _SESSIONS.pop(sid, None)


def test_ordinary_day_answer_at_await_day_is_unaffected_by_the_specialty_switch_check():
    sid = 'test-ordinary-day-unaffected'
    start(sid)
    step(sid, 'اطفال')
    resp, done, _ = step(sid, 'الاحد')
    assert done is False
    assert 'ما الوقت المناسب' in resp
    session = _SESSIONS.get(sid)
    assert session['specialty'] == 'أطفال'
    _SESSIONS.pop(sid, None)


# Found live 2026-10-21 (manual Chrome exploratory testing, same day as the
# fixes above): the specialty-switch fix was first tried as an inline patch
# inside await_day's own branch only -- confirmed live that the IDENTICAL
# gap exists at await_doctor/await_time/await_phone too (each with its own
# "I didn't understand" message swallowing the switch attempt instead), so
# it was generalized into one shared, top-level check
# (_maybe_switch_specialty) covering every state that already has a
# specialty chosen, rather than four separate per-state copies.
def test_specialty_switch_at_await_doctor_restarts_with_the_new_specialty():
    sid = 'test-specialty-switch-at-doctor'
    start(sid)
    step(sid, 'باطنية')  # 2-doctor specialty -> await_doctor, no auto-select
    resp, done, _ = step(sid, 'لا ابغى باطنية ابغى قلب')
    assert done is False
    assert 'لم أتعرف على الطبيب' not in resp
    session = _SESSIONS.get(sid)
    assert session['specialty'] == 'قلبية وصدرية'
    _SESSIONS.pop(sid, None)


def test_specialty_switch_at_await_time_restarts_with_the_new_specialty():
    sid = 'test-specialty-switch-at-time'
    start(sid)
    step(sid, 'اطفال')
    step(sid, 'الاحد')  # now at await_time
    resp, done, _ = step(sid, 'لا ابغى اطفال ابغى قلب')
    assert done is False
    assert 'لم أفهم الوقت' not in resp
    session = _SESSIONS.get(sid)
    assert session['specialty'] == 'قلبية وصدرية'
    _SESSIONS.pop(sid, None)


def test_specialty_switch_at_await_phone_restarts_with_the_new_specialty():
    sid = 'test-specialty-switch-at-phone'
    start(sid)
    step(sid, 'اطفال')
    step(sid, 'الاحد')
    step(sid, '10 صباحا')  # now at await_phone
    resp, done, _ = step(sid, 'لا ابغى اطفال ابغى قلب')
    assert done is False
    assert 'رقم جوال صحيح' not in resp
    session = _SESSIONS.get(sid)
    assert session['specialty'] == 'قلبية وصدرية'
    _SESSIONS.pop(sid, None)
