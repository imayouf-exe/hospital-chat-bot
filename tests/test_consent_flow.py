from chatbot import consent_flow


def _fresh_session_id(suffix: str) -> str:
    return f'test-consent-{suffix}'


def test_start_returns_consent_prompt_and_marks_pending():
    sid = _fresh_session_id('start')
    response = consent_flow.start(sid, 'أبغى أحجز موعد')
    assert 'موافق' in response
    assert consent_flow.is_pending(sid) is True
    assert consent_flow.has_given_consent(sid) is False


def test_affirmative_reply_gives_consent_and_replays_first_message():
    sid = _fresh_session_id('affirmative')
    consent_flow.start(sid, 'أبغى أحجز موعد')
    terminal_response, replay_message = consent_flow.step(sid, 'أوافق')
    assert terminal_response is None
    assert replay_message == 'أبغى أحجز موعد'
    assert consent_flow.has_given_consent(sid) is True
    assert consent_flow.is_pending(sid) is False


def test_negative_reply_declines_and_clears_state():
    sid = _fresh_session_id('negative')
    consent_flow.start(sid, 'أبغى أحجز موعد')
    terminal_response, replay_message = consent_flow.step(sid, 'لا أوافق')
    assert replay_message is None
    assert 'إنهاء' in terminal_response
    assert consent_flow.has_given_consent(sid) is False
    assert consent_flow.is_pending(sid) is False


def test_declined_session_gets_a_fresh_prompt_later_not_locked_out():
    sid = _fresh_session_id('re-prompt')
    consent_flow.start(sid, 'أبغى أحجز موعد')
    consent_flow.step(sid, 'لا أوافق')
    # no lingering state - a later message should be treated as brand new
    assert consent_flow.is_pending(sid) is False
    assert consent_flow.has_given_consent(sid) is False


def test_unclear_reply_reprompts_and_stays_pending():
    sid = _fresh_session_id('unclear')
    consent_flow.start(sid, 'أبغى أحجز موعد')
    terminal_response, replay_message = consent_flow.step(sid, 'وش تقصد')
    assert replay_message is None
    assert 'لم أفهم' in terminal_response
    assert consent_flow.is_pending(sid) is True


# Found live (2026-10-16, 6-agent QA sweep, agent 5): a bare substring check
# for "أوافق" treated any message merely CONTAINING it as consent given,
# including hedged/deferred replies that aren't actual consent.
def test_hedged_deferred_reply_is_not_treated_as_consent():
    sid = _fresh_session_id('hedged')
    consent_flow.start(sid, 'أبغى أحجز موعد')
    terminal_response, replay_message = consent_flow.step(sid, 'ممكن أوافق بعدين، ما عندي وقت الحين')
    assert replay_message is None
    assert 'لم أفهم' in terminal_response
    assert consent_flow.has_given_consent(sid) is False
    assert consent_flow.is_pending(sid) is True


def test_long_hesitant_sentence_mentioning_consent_word_is_not_consent():
    sid = _fresh_session_id('hesitant')
    consent_flow.start(sid, 'أبغى أحجز موعد')
    terminal_response, replay_message = consent_flow.step(
        sid, 'لو توضحلي أكثر عن الموضوع ممكن أوافق'
    )
    assert replay_message is None
    assert consent_flow.has_given_consent(sid) is False


def test_short_affirmative_with_extra_words_still_gives_consent():
    sid = _fresh_session_id('short-affirmative')
    consent_flow.start(sid, 'أبغى أحجز موعد')
    terminal_response, replay_message = consent_flow.step(sid, 'نعم أوافق على ذلك')
    assert terminal_response is None
    assert replay_message == 'أبغى أحجز موعد'
    assert consent_flow.has_given_consent(sid) is True


# Found live (2026-10-20, multi-slot audit): a bundled affirmative reply
# used to always replay the STALE pre-consent pending_message instead of
# the new request just typed -- a silent mismatch (the response looks
# unrelated to what the patient just said), worse than an obvious re-ask.
def test_bundled_affirmative_with_new_request_replays_the_new_request_not_the_stale_one():
    sid = _fresh_session_id('bundled-new-request')
    consent_flow.start(sid, 'مرحبا')
    terminal_response, replay_message = consent_flow.step(sid, 'أوافق ابغى احجز دكتور قلب')
    assert terminal_response is None
    # replay_message is normalized text (same precedent as booking_flow.py's
    # _redirect_remainder() — see that function's own docstring for why).
    assert replay_message == 'ابغي احجز دكتور قلب'  # the NEW request, not 'مرحبا'
    assert consent_flow.has_given_consent(sid) is True


# Found live (2026-10-20, multi-slot audit): _MAX_AFFIRMATIVE_TOKENS = 6
# blocked consent itself on a longer bundled reply -- a clearly-consenting
# patient stayed stuck in the pending-consent loop just because their
# message ran past 6 tokens.
def test_long_bundled_affirmative_still_gives_consent_and_extracts_the_request():
    sid = _fresh_session_id('long-bundled')
    consent_flow.start(sid, 'مرحبا')
    terminal_response, replay_message = consent_flow.step(
        sid, 'أوافق، ابغى احجز موعد مع دكتور قلب يوم الاحد الساعة 5'
    )
    assert terminal_response is None
    assert consent_flow.has_given_consent(sid) is True
    assert replay_message is not None and 'ابغي احجز موعد' in replay_message


def test_bundled_affirmative_without_a_desire_word_still_replays_the_pending_message():
    # Control: elaboration on the agreement itself ("تماماً", no desire
    # word) must still fall back to the original pending_message, same as
    # the short "نعم أوافق على ذلك" case above -- confirms the new leading-
    # affirmative path doesn't override pending_message any time there's
    # SOME trailing text, only when that text is a genuine new request.
    sid = _fresh_session_id('bundled-no-desire-word')
    consent_flow.start(sid, 'أبغى أحجز موعد')
    terminal_response, replay_message = consent_flow.step(sid, 'أوافق تماماً على ذلك')
    assert terminal_response is None
    assert replay_message == 'أبغى أحجز موعد'
    assert consent_flow.has_given_consent(sid) is True


# Found live (2026-10-20, dialogue-flow research pass): the universal
# escape word ("إلغاء") that works in every other flow did nothing here --
# it matched none of _AFFIRMATIVE/_NEGATIVE/_HEDGE_MARKERS and fell to the
# generic "لم أفهم ردك", at the one gate every conversation must pass.
def test_cancel_word_declines_same_as_explicit_negative():
    sid = _fresh_session_id('cancel-word')
    consent_flow.start(sid, 'مرحبا')
    terminal_response, replay_message = consent_flow.step(sid, 'إلغاء')
    assert replay_message is None
    assert 'إنهاء' in terminal_response
    assert consent_flow.has_given_consent(sid) is False
    assert consent_flow.is_pending(sid) is False


def test_other_cancel_word_spellings_also_decline():
    for word in ('الغاء', 'كنسل', 'توقف'):
        sid = _fresh_session_id(f'cancel-word-{word}')
        consent_flow.start(sid, 'مرحبا')
        terminal_response, replay_message = consent_flow.step(sid, word)
        assert replay_message is None
        assert consent_flow.has_given_consent(sid) is False


# Found live (2026-10-20, dialogue-flow research pass): booking_flow.py/
# triage_flow.py's own _normalize() strip zero-width characters --
# consent_flow.py's independent copy never got that fix ported over, at
# the one gate every conversation must pass through.
def test_zero_width_space_in_affirmative_reply_still_gives_consent():
    sid = _fresh_session_id('zwsp')
    zwsp = '​'
    consent_flow.start(sid, 'مرحبا')
    terminal_response, replay_message = consent_flow.step(sid, f'او{zwsp}افق')
    assert terminal_response is None
    assert consent_flow.has_given_consent(sid) is True


# Found live (2026-10-20, QA sweep, High finding 2): the plain cancel-word
# check ran before _leading_affirmative_remainder() ever got a turn, and
# matched _CANCEL_WORDS ("لا ابغى"/"لا أريد") as a bare substring anywhere
# in the message -- so a perfectly natural "I agree, I just don't want X"
# reply tripped the unrelated cancel word and declined the whole
# conversation, even though the patient clearly opened with "أوافق".
def test_leading_affirmative_with_unrelated_cancel_word_later_still_gives_consent():
    sid = _fresh_session_id('bundled-affirmative-cancel-word')
    consent_flow.start(sid, 'مرحبا')
    terminal_response, replay_message = consent_flow.step(
        sid, 'أوافق بس لا ابغى اشترك بالنشرة البريدية'
    )
    assert terminal_response is None
    assert consent_flow.has_given_consent(sid) is True

    sid2 = _fresh_session_id('bundled-affirmative-cancel-word-2')
    consent_flow.start(sid2, 'مرحبا')
    terminal_response2, _ = consent_flow.step(sid2, 'أوافق لا أريد التفاصيل الإضافية')
    assert terminal_response2 is None
    assert consent_flow.has_given_consent(sid2) is True


def test_genuine_decline_without_leading_affirmative_still_declines():
    # Regression guard for the fix above: a bare cancel word with no
    # leading affirmative must still decline exactly as before.
    sid = _fresh_session_id('genuine-decline-unaffected')
    consent_flow.start(sid, 'مرحبا')
    terminal_response, _ = consent_flow.step(sid, 'إلغاء')
    assert terminal_response == consent_flow._DECLINE_MESSAGE
    assert consent_flow.has_given_consent(sid) is False
