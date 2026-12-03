from chatbot import disambiguation_flow


def _fresh_session_id(suffix: str) -> str:
    return f'test-disambig-{suffix}'


def test_start_lists_both_candidates_with_labels():
    sid = _fresh_session_id('start')
    response = disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    assert disambiguation_flow.is_disambiguation_active(sid) is True
    assert 'الاستفسار عن حجز موجود' in response
    assert 'إلغاء أو تعديل موعد' in response
    assert '1)' in response and '2)' in response


def test_picking_first_candidate_resolves_it():
    sid = _fresh_session_id('pick-1')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, '1')
    assert terminal_response is None
    assert resolved_intent == 'check_booking'
    assert disambiguation_flow.is_disambiguation_active(sid) is False


def test_picking_second_candidate_resolves_it():
    sid = _fresh_session_id('pick-2')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, '2')
    assert terminal_response is None
    assert resolved_intent == 'cancel_appointment'


def test_cancel_word_ends_flow_with_terminal_response():
    sid = _fresh_session_id('cancel')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, 'إلغاء')
    assert resolved_intent is None
    assert 'تم الإلغاء' in terminal_response
    assert disambiguation_flow.is_disambiguation_active(sid) is False


def test_unrecognized_reply_clears_state_and_resolves_nothing():
    # neither a valid number nor a cancel word — caller is expected to
    # re-run the full pipeline on this input instead
    sid = _fresh_session_id('unrecognized')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, 'أبغى أعرف مواعيد الدوام')
    assert terminal_response is None
    assert resolved_intent is None
    assert disambiguation_flow.is_disambiguation_active(sid) is False


def test_out_of_range_number_treated_as_unrecognized():
    sid = _fresh_session_id('out-of-range')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, '5')
    assert terminal_response is None
    assert resolved_intent is None


def test_step_without_active_session_returns_error_message():
    sid = _fresh_session_id('no-session')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, '1')
    assert resolved_intent is None
    assert terminal_response is not None


# Found live (2026-10-20, round-2 typing sweep): step()'s old bare
# `re.search(r'\d+', user_input)` matched ANY digit anywhere in the
# message, so restating the original question with an unrelated time
# ("عندي موعد الساعة 1 الظهر") silently resolved to candidates[0] instead
# of correctly falling through to a full pipeline replay on the new text.
def test_stray_digit_in_unrelated_message_does_not_resolve():
    sid = _fresh_session_id('stray-digit')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, 'عندي موعد الساعة 1 الظهر')
    assert terminal_response is None
    assert resolved_intent is None


def test_trailing_punctuation_digit_still_resolves():
    sid = _fresh_session_id('trailing-punct')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, '1.')
    assert resolved_intent == 'check_booking'


def test_filler_word_prefixed_digit_still_resolves():
    sid = _fresh_session_id('filler-word')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, 'رقم 2')
    assert resolved_intent == 'cancel_appointment'


def test_eastern_arabic_digit_still_resolves():
    sid = _fresh_session_id('eastern-digit')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    terminal_response, resolved_intent = disambiguation_flow.step(sid, '٢')
    assert resolved_intent == 'cancel_appointment'


# Found live (2026-10-20, multi-slot audit): start() already stored
# original_input, but nothing ever read it back -- a specialty+doctor+day
# bundled into the original ambiguous question was silently discarded the
# instant the patient picked a numbered option, since the resolved intent
# was dispatched using the short index-pick reply itself ('1') as if it
# were the full message.
def test_get_original_input_available_before_step_pops_the_session():
    sid = _fresh_session_id('original-input')
    disambiguation_flow.start(sid, ['book_appointment', 'check_booking'], 'ابغى احجز عند دكتور قلب يوم الاحد')
    assert disambiguation_flow.get_original_input(sid) == 'ابغى احجز عند دكتور قلب يوم الاحد'
    disambiguation_flow.step(sid, '1')
    # step() pops the session -- the original message is gone after, same
    # as every other piece of this session's state.
    assert disambiguation_flow.get_original_input(sid) is None


def test_get_original_input_returns_none_for_no_active_session():
    assert disambiguation_flow.get_original_input(_fresh_session_id('never-started')) is None


# Found live (2026-10-20, dialogue-flow research pass): booking_flow.py/
# triage_flow.py's own _normalize() strip zero-width characters -- this
# file's independent copy never got that fix ported over.
def test_cancel_word_with_zero_width_space_still_cancels():
    sid = _fresh_session_id('zwsp-cancel')
    disambiguation_flow.start(sid, ['check_booking', 'cancel_appointment'], 'وش صار بحجزي بكرة')
    zwsp = '​'
    terminal_response, resolved_intent = disambiguation_flow.step(sid, f'الغا{zwsp}ء')
    assert resolved_intent is None
    assert 'تم الإلغاء' in terminal_response
    assert disambiguation_flow.is_disambiguation_active(sid) is False
