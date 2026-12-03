import json
import threading
import uuid
from unittest.mock import patch
from chatbot.pipeline import (
    chat,
    _classify,
    _load_model,
    ClassificationResult,
    _tier2_accept,
    _is_margin_only_rejection,
    _is_non_arabic,
    _TRANSLITERATED_BOOKING_PATTERN,
    _get_active_flow,
    _dispatch_intent,
    _emergency_minimizer_supplement,
)
from chatbot.db import get_db
from chatbot.handlers import get_response
from chatbot.tickets import TRIGGER_INTENTS
from chatbot import booking_flow, triage_flow, refill_flow, consent_flow, disambiguation_flow


def test_strong_intent_high_confidence_accepted():
    assert _tier2_accept('check_booking', 0.90, 0.50) is True


def test_weak_intent_rejected_at_default_threshold():
    # visitor_info has a raised threshold (0.80) due to its weak f1 (0.57) —
    # 0.65 confidence used to pass under the old flat 0.60 threshold
    assert _tier2_accept('visitor_info', 0.65, 0.50) is False


def test_weak_intent_accepted_above_its_raised_threshold():
    assert _tier2_accept('visitor_info', 0.85, 0.50) is True


def test_ambiguous_top1_top2_margin_rejected():
    # confidence clears the threshold, but top-1/top-2 are too close to trust
    assert _tier2_accept('doctor_info', 0.65, 0.05) is False


def test_default_threshold_unchanged_for_unlisted_intents():
    assert _tier2_accept('book_appointment', 0.60, 0.50) is True
    assert _tier2_accept('book_appointment', 0.59, 0.50) is False


def test_classify_returns_a_float_energy_score():
    # ENGINE_HALLUCINATION_MITIGATION_RESEARCH_2026-10-22.md, section 3 --
    # log-only OOD signal, never gates acceptance (see _tier2_accept above,
    # which is unaffected: it still only takes intent/confidence/margin).
    _load_model()
    intent, confidence, margin, runner_up, energy, conformal_set = _classify('من الدكتور الي يشوف القلب')
    assert isinstance(energy, float)
    assert isinstance(intent, str)
    assert isinstance(conformal_set, list)
    # The argmax is always first in a non-empty conformal set, since it has
    # the highest probability by construction -- only an (unlikely, for
    # this high-confidence phrase) empty set would have no first element.
    if conformal_set:
        assert conformal_set[0] == intent


def test_tier2_classified_log_event_fires_on_accept_and_reject():
    with patch('chatbot.pipeline.logger') as mock_logger:
        sid = f"test-tier2-classified-{uuid.uuid4().hex[:8]}"
        chat('مرحبا', session_id=sid)
        chat('أوافق', session_id=sid)
        # Known Tier-2 accept (see test_human_escalation_tier0_and_tier2_responses_match).
        chat('ما ابي اتكلم مع بوت، ابي احد يرد علي', session_id=sid)

    events = [c.args[0] for c in mock_logger.info.call_args_list]
    assert 'tier2_classified' in events

    classified_calls = [c for c in mock_logger.info.call_args_list if c.args[0] == 'tier2_classified']
    fields = classified_calls[-1].kwargs['extra']
    assert set(fields.keys()) == {'intent', 'confidence', 'margin', 'energy', 'accepted'}
    assert isinstance(fields['energy'], float)
    assert isinstance(fields['accepted'], bool)
    # No raw user_input logged, matching tier1_near_miss/tier1_embedding_near_miss precedent.
    assert 'user_input' not in fields and 'text' not in fields


# C3 gate-interaction tests -- none of these three new branches has ever
# fired naturally on the known 384-phrase corpus (verified directly:
# chat()'d every regression-suite phrase through a real consent-granted
# session and confirmed zero tier2_conformal_* log events), so _classify()
# is mocked to force each specific (intent, conformal_set) combination
# deterministically rather than hunting for a real phrase that happens to
# land there. The phrase used throughout is a known, pre-existing Tier-2
# accept (see test_human_escalation_tier0_and_tier2_responses_match) --
# _classify()'s mocked return is what actually drives each branch, the
# phrase itself just needs to clear Tier 0/Tier 1 unmatched so the real
# code path reaches the (mocked) Tier-2 call at all.
_TIER2_REACHING_PHRASE = 'ما ابي اتكلم مع بوت، ابي احد يرد علي'


def test_conformal_empty_set_overrides_an_otherwise_accepted_answer_to_tier3():
    # wait_time's own per-intent threshold (0.35) sits below
    # 1 - _CONFORMAL_TAU (0.3602) -- the one real edge case where
    # _tier2_accept() can say yes while the conformal set is still empty.
    fake_result = ClassificationResult(
        intent='wait_time', confidence=0.40, margin=0.20,
        runner_up='home_care', energy=-5.0, conformal_set=[],
    )
    with patch('chatbot.pipeline._classify', return_value=fake_result), \
         patch('chatbot.pipeline.logger') as mock_logger:
        result = chat(_TIER2_REACHING_PHRASE, session_id=None)

    assert result['tier'] == 3
    events = [c.args[0] for c in mock_logger.info.call_args_list]
    assert 'tier2_conformal_empty_set_override' in events
    assert 'tier2_conformal_disambiguation' not in events


def test_conformal_emergency_shadow_overrides_a_different_accepted_intent_to_tier3():
    # AraBERT's own top choice is doctor_info (accepted), but the
    # calibrated conformal set shows emergency as a real residual
    # candidate -- must not silently commit to doctor_info.
    fake_result = ClassificationResult(
        intent='doctor_info', confidence=0.90, margin=0.80,
        runner_up='emergency', energy=-5.0, conformal_set=['doctor_info', 'emergency'],
    )
    with patch('chatbot.pipeline._classify', return_value=fake_result), \
         patch('chatbot.pipeline.logger') as mock_logger:
        result = chat(_TIER2_REACHING_PHRASE, session_id=None)

    assert result['tier'] == 3
    events = [c.args[0] for c in mock_logger.info.call_args_list]
    assert 'tier2_conformal_emergency_shadow_override' in events


def test_conformal_two_plus_set_routes_to_disambiguation_not_a_silent_accept():
    sid = f"test-conformal-disambig-{uuid.uuid4().hex[:8]}"
    consent_flow._CONSENT_SESSIONS[sid] = {'state': 'given'}  # skip the consent round-trip entirely

    fake_result = ClassificationResult(
        intent='doctor_info', confidence=0.90, margin=0.80,
        runner_up='department_info', energy=-5.0,
        conformal_set=['doctor_info', 'department_info'],
    )
    with patch('chatbot.pipeline._classify', return_value=fake_result), \
         patch('chatbot.pipeline.logger') as mock_logger:
        result = chat(_TIER2_REACHING_PHRASE, session_id=sid)

    assert result['tier'] == 2
    assert result['intent'] is None  # same shape as the existing margin-only disambiguation path
    assert disambiguation_flow.is_disambiguation_active(sid)
    events = [c.args[0] for c in mock_logger.info.call_args_list]
    assert 'tier2_conformal_disambiguation' in events


def test_conformal_never_overrides_a_genuine_emergency_classification():
    # The one invariant that must never regress: an accepted `emergency`
    # classification always dispatches immediately, no matter what the
    # conformal set contains -- never downgraded to disambiguation or Tier 3.
    fake_result = ClassificationResult(
        intent='emergency', confidence=0.95, margin=0.90,
        runner_up='doctor_info', energy=-5.0,
        conformal_set=['emergency', 'doctor_info'],  # 2+ members, would normally trigger disambiguation
    )
    with patch('chatbot.pipeline._classify', return_value=fake_result), \
         patch('chatbot.pipeline.logger') as mock_logger:
        result = chat(_TIER2_REACHING_PHRASE, session_id=None)

    assert result['tier'] == 2
    assert result['intent'] == 'emergency'
    events = [c.args[0] for c in mock_logger.info.call_args_list]
    assert 'tier2_conformal_empty_set_override' not in events
    assert 'tier2_conformal_emergency_shadow_override' not in events
    assert 'tier2_conformal_disambiguation' not in events


def test_v1_11_recalibrated_thresholds():
    # Recalibrated 2026-09-20 against v1.10a's actual confidence
    # distribution (see the comment above _INTENT_THRESHOLDS) — locking
    # these in so a future change doesn't silently drift back toward the
    # stale v1.2-f1-bucketed values.
    assert _tier2_accept('visitor_info', 0.75, 0.50) is True
    assert _tier2_accept('visitor_info', 0.74, 0.50) is False
    assert _tier2_accept('home_care', 0.50, 0.50) is True
    assert _tier2_accept('home_care', 0.49, 0.50) is False
    assert _tier2_accept('wait_time', 0.35, 0.50) is True
    assert _tier2_accept('wait_time', 0.34, 0.50) is False
    # prescription_info's raised threshold was removed (no longer
    # empirically justified) — it now uses the flat default like any
    # unlisted intent
    assert _tier2_accept('prescription_info', 0.60, 0.50) is True
    assert _tier2_accept('prescription_info', 0.59, 0.50) is False


def test_margin_only_rejection_true_when_confidence_clears_but_margin_thin():
    # confidence alone would pass this intent's threshold; margin is what fails
    assert _is_margin_only_rejection('book_appointment', 0.65, 0.05) is True


def test_margin_only_rejection_false_when_confidence_itself_too_low():
    # low confidence AND thin margin — genuinely unsure, not "torn between two"
    assert _is_margin_only_rejection('book_appointment', 0.30, 0.05) is False


def test_margin_only_rejection_false_when_accepted_outright():
    assert _is_margin_only_rejection('book_appointment', 0.90, 0.50) is False


def test_margin_only_rejection_respects_raised_per_intent_threshold():
    # visitor_info needs 0.80 confidence — 0.65 doesn't clear it even though
    # it would for a default-threshold intent, so this is a low-confidence
    # rejection, not a margin-only one
    assert _is_margin_only_rejection('visitor_info', 0.65, 0.05) is False
    assert _is_margin_only_rejection('visitor_info', 0.85, 0.05) is True


def test_english_input_detected_as_non_arabic():
    assert _is_non_arabic('Hello, do you have parking?') is True


def test_arabic_input_not_flagged_non_arabic():
    assert _is_non_arabic('مرحبا هل يوجد موقف سيارات') is False


def test_mixed_arabic_and_latin_treated_as_arabic():
    # Arabic text with an occasional Latin word (e.g. "WiFi") shouldn't be
    # routed away from the normal pipeline
    assert _is_non_arabic('مرحبا hello') is False


def test_digits_only_not_flagged_non_arabic():
    # no alphabetic signal either way — let the normal pipeline handle it
    assert _is_non_arabic('123456') is False


def test_transliterated_booking_phrases_match():
    assert _TRANSLITERATED_BOOKING_PATTERN.search('abgha ahjez maw3ed')
    assert _TRANSLITERATED_BOOKING_PATTERN.search('bidi ahjez hajez')
    assert _TRANSLITERATED_BOOKING_PATTERN.search('ureed ahjez maweid ma3 doctor')


def test_unrelated_english_does_not_match_transliterated_booking():
    assert _TRANSLITERATED_BOOKING_PATTERN.search('Hello, what are your working hours?') is None
    assert _TRANSLITERATED_BOOKING_PATTERN.search('is there free parking here') is None


# Found live (2026-10-20, round-2 pre-classifier sweep): Tier-0's inline
# human_escalation branch built its own standalone response string instead
# of reusing get_response()/_STATIC — identical intent, genuinely worse
# wording than the Tier-2 path, which drops the "call 920000000 if urgent"
# guidance entirely. Confirmed the two paths now produce identical text.
def test_human_escalation_tier0_and_tier2_responses_match():
    sid_tier0 = f"test-escalation-tier0-{uuid.uuid4().hex[:8]}"
    chat('أريد التحدث مع موظف', session_id=sid_tier0)
    r0 = chat('أوافق', session_id=sid_tier0)
    assert r0['tier'] == 0
    assert '920000000' in r0['response']

    sid_tier2 = f"test-escalation-tier2-{uuid.uuid4().hex[:8]}"
    chat('مرحبا', session_id=sid_tier2)
    chat('أوافق', session_id=sid_tier2)
    r2 = chat('ما ابي اتكلم مع بوت، ابي احد يرد علي', session_id=sid_tier2)
    assert r2['tier'] == 2
    assert r2['intent'] == 'human_escalation'
    assert '920000000' in r2['response']

    # Strip the ticket number (differs per call) before comparing.
    import re as _re
    norm = lambda s: _re.sub(r'#\d+', '#X', s)
    assert norm(r0['response']) == norm(r2['response'])


def test_human_escalation_creates_ticket_and_reports_number():
    session_id = f"test-escalation-{uuid.uuid4().hex[:8]}"
    chat('أريد التحدث مع موظف', session_id=session_id)
    result = chat('أوافق', session_id=session_id)

    assert result['tier'] == 0
    assert result['intent'] == 'human_escalation'
    assert 'رقم طلبك' in result['response']

    row = get_db().execute(
        "SELECT intent, message, status FROM tickets WHERE session_id = ?", (session_id,)
    ).fetchone()
    assert row is not None
    assert row['intent'] == 'human_escalation'
    assert row['message'] == 'أريد التحدث مع موظف'
    assert row['status'] == 'مفتوح'

    get_db().execute("DELETE FROM tickets WHERE session_id = ?", (session_id,))
    get_db().commit()


def test_patient_id_survives_the_consent_replay_and_reaches_the_ticket():
    # PLAN_2026-09-22.md item 6, soft-link approach: chat()'s patient_id
    # kwarg (set by api/app.py from an Authorization token) must still reach
    # _dispatch_intent()/create_ticket() after the consent-gate replay
    # recurses back into chat() with the original message.
    session_id = f"test-escalation-patient-id-{uuid.uuid4().hex[:8]}"
    chat('أريد التحدث مع موظف', session_id=session_id, patient_id=777)
    chat('أوافق', session_id=session_id, patient_id=777)

    row = get_db().execute(
        "SELECT patient_id FROM tickets WHERE session_id = ?", (session_id,)
    ).fetchone()
    assert row['patient_id'] == 777

    get_db().execute("DELETE FROM tickets WHERE session_id = ?", (session_id,))
    get_db().commit()


def _consented_session() -> str:
    """A session_id that has already given consent via a throwaway greeting,
    so the caller's real messages are processed immediately instead of the
    first one being swallowed by the consent-gate's own replay mechanism
    (see test_consenting_replays_the_original_first_message below)."""
    session_id = f"test-triage-pipeline-{uuid.uuid4().hex[:8]}"
    chat('مرحبا', session_id=session_id)
    chat('أوافق', session_id=session_id)
    return session_id


def _cleanup_triage(session_id: str):
    get_db().execute("DELETE FROM triage_log WHERE session_id = ?", (session_id,))
    get_db().commit()


# Found live (2026-10-20, multi-slot audit): pipeline.py's Tier-0
# medication_refill branch never passed trigger_text to start_refill(),
# unlike its book_appointment sibling a few lines above -- confirms the
# pipeline.py wiring, not just refill_flow.py's own unit-level fix.
# Found live (2026-10-20, multi-slot audit): a bundled, multi-slot message
# long enough to miss its own intent's Tier-0 max_tokens cutoff could still
# score high enough against an unrelated FAQ entry to return a canned
# answer at Tier 1, discarding every slot and never reaching Tier 2's
# classifier or a stateful flow at all. Confirmed live: this exact message
# scored 0.8136 against the FAQ "كيف أحجز موعد عبر التطبيق" before this
# fix (above the 0.65 threshold), returning a generic app-usage answer
# instead of the bundled specialty+day actually given.
#
# Known, documented limitation NOT closed by this fix: a bundled message
# that doesn't match ANY Tier-0 regex at all (not just one that matched
# but was too long) is unaffected -- e.g. "اعرف الدكتور الموجود الاحد"
# phrasing doesn't match doctor_info's own patterns (which require "من
# الدكتور"-style phrasing), so it was never a length-rejected Tier-0 match
# to begin with. Closing that broader case would need either widening
# Tier-0's regex coverage or weakening Tier-1's FAQ matching generally,
# both out of scope for this narrow fix.
def test_long_bundled_message_skips_faq_and_reaches_booking_flow():
    session_id = _consented_session()
    try:
        result = chat(
            'كيف أحجز موعد عبر التطبيق مع دكتور قلب يوم الاحد الساعة خمسة ورقم جوالي 0501234567',
            session_id=session_id,
        )
        assert result['tier'] == 2
        assert result['intent'] == 'book_appointment'
        assert 'اخترت د. خالد السالم' in result['response']
    finally:
        booking_flow._SESSIONS.pop(session_id, None)


# Found live (2026-10-20, multi-slot audit): pipeline.py's disambiguation
# dispatch always used the short index-pick reply ('1') as the text handed
# to _dispatch_intent(), discarding whatever slots were bundled into the
# original ambiguous message. Manually seeds a disambiguation session
# (dormant in production today, per CLAUDE.md -- zero real margin-only-
# rejections across all 384 known benchmark phrases) to exercise
# pipeline.py's real dispatch code path directly, same technique the
# concurrency tests above use for their own hard-to-trigger-naturally
# scenarios.
def test_disambiguation_resolution_uses_original_message_not_the_index_reply():
    session_id = _consented_session()
    try:
        disambiguation_flow.start(
            session_id, ['book_appointment', 'check_booking'], 'ابغى احجز عند دكتور قلب يوم الاحد الساعة خمسة'
        )
        result = chat('1', session_id=session_id)
        assert result['intent'] == 'book_appointment'
        assert 'اخترت د. خالد السالم' in result['response']
        assert 'تم تحديد الأحد' in result['response']
    finally:
        booking_flow._SESSIONS.pop(session_id, None)
        disambiguation_flow._DISAMBIG_SESSIONS.pop(session_id, None)


# Found live (2026-10-20, dialogue-flow research pass): _get_active_flow()
# reported lookup/cancel/booking/refill/triage but never consent or
# disambiguation, despite both being the same kind of multi-turn
# server-side state every other flow in that list already is -- a reload
# mid-consent-gate or mid-disambiguation-prompt told the client nothing
# was pending at all.
def test_active_flow_reports_consent_while_pending():
    sid = f"test-active-flow-consent-{uuid.uuid4().hex[:8]}"
    chat('مرحبا', session_id=sid)
    assert _get_active_flow(sid) == 'consent'
    chat('أوافق', session_id=sid)
    assert _get_active_flow(sid) is None
    get_db().execute("DELETE FROM flow_state WHERE session_id = ?", (sid,))
    get_db().commit()


def test_active_flow_reports_disambiguation_while_pending():
    sid = f"test-active-flow-disambig-{uuid.uuid4().hex[:8]}"
    disambiguation_flow.start(sid, ['book_appointment', 'check_booking'], 'وش صار بحجزي بكرة')
    assert _get_active_flow(sid) == 'disambiguation'
    disambiguation_flow._DISAMBIG_SESSIONS.pop(sid, None)


def test_medication_refill_trigger_extracts_bundled_phone_via_chat():
    session_id = _consented_session()
    try:
        result = chat('أبي أجدد وصفتي رقم جوالي 0551000001', session_id=session_id)
        assert result['intent'] == 'medication_refill'
        assert 'أملوديبين' in result['response'] or 'إنداباميد' in result['response']
    finally:
        refill_flow._REFILL_SESSIONS.pop(session_id, None)


def test_symptom_triage_trigger_starts_flow():
    session_id = _consented_session()
    try:
        result = chat('فحص الأعراض', session_id=session_id)
        assert result['tier'] == 0
        assert result['intent'] == 'symptom_triage'
        assert 'الرأس' in result['response']
    finally:
        _cleanup_triage(session_id)


def test_symptom_triage_full_flow_via_chat_reaches_result_and_declines_booking():
    session_id = _consented_session()
    try:
        chat('فحص الأعراض', session_id=session_id)
        chat('الرأس', session_id=session_id)
        chat('صداع', session_id=session_id)
        chat('خفيف', session_id=session_id)
        chat('أقل من يوم', session_id=session_id)
        result = chat('لا', session_id=session_id)  # no red flag
        assert result['intent'] == 'symptom_triage'
        assert '[عادي]' in result['response']

        result = chat('لا', session_id=session_id)  # decline booking
        assert result['intent'] == 'symptom_triage'
        assert 'الأطباء المتاحون' not in result['response']
    finally:
        _cleanup_triage(session_id)


def test_symptom_triage_booking_handoff_via_chat_shows_doctor_list():
    # قلبية وصدرية has exactly one active doctor, so the handoff now
    # auto-selects straight to a doctor confirmation (2026-10-20) instead of
    # showing a doctor list naming the specialty — asserted against session
    # state instead of response text, which no longer names the specialty.
    session_id = _consented_session()
    try:
        chat('فحص الأعراض', session_id=session_id)
        chat('الصدر', session_id=session_id)
        chat('ألم في الصدر', session_id=session_id)
        chat('شديد', session_id=session_id)
        chat('أقل من يوم', session_id=session_id)
        chat('لا', session_id=session_id)  # no red flag -> result + booking offer
        result = chat('نعم', session_id=session_id)  # accept booking
        assert 'اخترت د. خالد السالم' in result['response']
        assert booking_flow._SESSIONS[session_id]['specialty'] == 'قلبية وصدرية'
    finally:
        _cleanup_triage(session_id)


# Found live (2026-10-20, multi-slot audit): the triage->booking handoff call
# (unlike its two sibling booking_flow.start() call sites elsewhere in this
# file) never passed trigger_text -- a day/time bundled into the "yes, book
# it" reply ("نعم يوم الاحد الساعة 5") was silently dropped even though
# booking_flow.start() already supports extracting it via the same
# opportunistic specialty+doctor+day/time logic every other trigger uses.
def test_symptom_triage_booking_acceptance_extracts_bundled_day():
    # الرأس -> صداع maps to أعصاب, which has a doctor who does NOT work
    # الأحد -- asserting the real-availability rejection message (rather
    # than a plain day-prompt) proves the bundled day was actually parsed
    # and validated, not silently discarded.
    session_id = _consented_session()
    try:
        chat('فحص الأعراض', session_id=session_id)
        chat('الرأس', session_id=session_id)
        chat('صداع', session_id=session_id)
        chat('خفيف', session_id=session_id)
        chat('أقل من يوم', session_id=session_id)
        chat('لا', session_id=session_id)
        result = chat('نعم يوم الاحد الساعة 5', session_id=session_id)
        assert 'غير متاح يوم الأحد' in result['response']
        assert 'اختر يوماً آخر' in result['response']
    finally:
        _cleanup_triage(session_id)


def test_symptom_triage_red_flag_reaches_emergency_via_chat():
    session_id = _consented_session()
    try:
        chat('فحص الأعراض', session_id=session_id)
        chat('البطن', session_id=session_id)
        chat('ألم في البطن', session_id=session_id)
        chat('شديد', session_id=session_id)
        chat('أقل من يوم', session_id=session_id)
        result = chat('نعم', session_id=session_id)  # red flag present
        assert '[طارئ]' in result['response']
        assert '997' in result['response']
    finally:
        _cleanup_triage(session_id)


def test_casual_symptom_mention_does_not_trigger_structured_triage():
    # PLAN_PHASE3_SCOPING.md's explicit design decision: only a deliberate
    # request ("فحص الأعراض") starts the structured flow — mentioning a
    # symptom mid-conversation keeps going to the existing Tier-3 path.
    session_id = _consented_session()
    try:
        result = chat('عندي صداع من الصبح', session_id=session_id)
        assert result['intent'] != 'symptom_triage'
    finally:
        _cleanup_triage(session_id)


def test_fresh_session_gets_consent_prompt_before_anything_else():
    session_id = f"test-consent-pipeline-{uuid.uuid4().hex[:8]}"
    result = chat('مرحبا', session_id=session_id)
    assert 'موافق' in result['response']
    assert result['intent'] is None


def test_consenting_replays_the_original_first_message():
    session_id = f"test-consent-pipeline-{uuid.uuid4().hex[:8]}"
    chat('مرحبا', session_id=session_id)
    result = chat('أوافق', session_id=session_id)
    assert result['intent'] == 'greeting'


def test_declining_ends_without_processing_the_message():
    session_id = f"test-consent-pipeline-{uuid.uuid4().hex[:8]}"
    chat('مرحبا', session_id=session_id)
    result = chat('لا أوافق', session_id=session_id)
    assert 'إنهاء' in result['response']
    assert result['intent'] is None


def test_sessionless_calls_skip_the_consent_gate():
    # no session_id -> no per-session state to gate on, same pattern every
    # other stateful flow in this pipeline already follows
    result = chat('مرحبا', session_id=None)
    assert result['intent'] == 'greeting'


def test_human_escalation_wired_for_tier2_readiness():
    # human_escalation isn't a trained AraBERT label yet (data/intents.csv
    # has samples staged, model not yet retrained) — these verify the
    # mechanism Tier 2 will use the moment it is, without needing the
    # retrained weights: a real static response (not the generic "didn't
    # understand" fallback) and ticket auto-creation via TRIGGER_INTENTS,
    # the same generic path complaint/second_opinion already use.
    assert 'human_escalation' in TRIGGER_INTENTS
    response = get_response('human_escalation', 'أبغى أتكلم مع موظف')
    assert response != "عذراً، لم أفهم طلبك. هل يمكنك توضيح ما تحتاجه؟"
    assert 'الدعم' in response


# Found live (2026-10-20, round-2 Category 2 concurrency investigation):
# every stateful flow's is_X_active() check and the start()/step() write
# that follows it are two separate round-trips with no lock spanning the
# gap -- under the live server's own app.run(threaded=True), two
# concurrent requests for the SAME session_id could both pass every
# is_X_active() check seeing nothing active, then both start a different
# flow, leaving two flows simultaneously "active" for one session. Fixed
# with chat()'s per-session RLock (see _session_locks above chat() itself),
# which fully serializes concurrent turns for one session_id -- a turn that
# starts second now deterministically sees the first turn's already-
# committed state, never races it. This first test proves the lock's core
# mutual-exclusion property directly (no two threads ever inside the locked
# region for the same session at once); the two below confirm what that
# guarantee actually resolves to for the specific bugs found live.
def test_session_lock_prevents_concurrent_turns_from_overlapping():
    import time
    from chatbot import pipeline

    sid = f"test-concurrency-lock-{uuid.uuid4().hex[:8]}"
    state = {'current': 0, 'max': 0}
    instrument_lock = threading.Lock()
    orig_chat_core = pipeline._chat_core

    def instrumented(user_input, session_id=None, patient_id=None):
        with instrument_lock:
            state['current'] += 1
            state['max'] = max(state['max'], state['current'])
        time.sleep(0.05)  # widen the window so real overlap would be caught
        try:
            return orig_chat_core(user_input, session_id, patient_id)
        finally:
            with instrument_lock:
                state['current'] -= 1

    pipeline._chat_core = instrumented
    try:
        t1 = threading.Thread(target=lambda: chat('مرحبا', session_id=sid))
        t2 = threading.Thread(target=lambda: chat('مرحبا', session_id=sid))
        t1.start(); t2.start()
        t1.join(); t2.join()
    finally:
        pipeline._chat_core = orig_chat_core

    assert state['max'] == 1, "two threads were inside _chat_core() for the same session_id at once"

    get_db().execute("DELETE FROM flow_state WHERE session_id = ?", (sid,))
    get_db().commit()


def test_concurrent_booking_and_triage_triggers_do_not_both_start():
    sid = f"test-concurrency-toctou-{uuid.uuid4().hex[:8]}"
    chat('مرحبا', session_id=sid)
    chat('أوافق', session_id=sid)

    def run_booking():
        chat('أبغى أحجز موعد عند دكتور قلب', session_id=sid)

    def run_triage():
        chat('فحص الأعراض', session_id=sid)

    t1 = threading.Thread(target=run_booking)
    t2 = threading.Thread(target=run_triage)
    t1.start(); t2.start()
    t1.join(); t2.join()

    # Whichever turn the lock let run first wins outright; the other's
    # is_X_active() checks (running only after the first turn fully
    # committed, never racing it) correctly see that flow already active
    # and never start a second, independent one of their own.
    booking_active = booking_flow.is_active(sid)
    triage_active = triage_flow.is_active(sid)
    assert not (booking_active and triage_active), (
        "both booking and triage flows ended up active simultaneously for one session"
    )
    assert booking_active or triage_active, "neither flow started at all"

    get_db().execute("DELETE FROM flow_state WHERE session_id = ?", (sid,))
    get_db().commit()


def test_concurrent_first_messages_do_not_silently_drop_one():
    sid = f"test-concurrency-consentrace-{uuid.uuid4().hex[:8]}"
    results = {}

    def send_a():
        results['a'] = chat('أبغى أحجز موعد عند دكتور قلب', session_id=sid)

    def send_b():
        results['b'] = chat('وش ساعات عمل المستشفى', session_id=sid)

    t1 = threading.Thread(target=send_a)
    t2 = threading.Thread(target=send_b)
    t1.start(); t2.start()
    t1.join(); t2.join()

    # The lock fully serializes the two turns: whichever ran first gets the
    # real, fresh consent prompt (and its message is the one stored as
    # pending_message); the one that ran second now deterministically sees
    # consent already pending and has its text correctly read as an
    # attempted reply to "do you consent?" instead -- since neither "أبغى
    # أحجز..." nor "وش ساعات..." is a yes/no answer, that reply resolves to
    # the UNCLEAR message. Both outcomes are real, visible responses; the
    # original bug was a SILENT overwrite with neither side ever knowing.
    responses = {results['a']['response'], results['b']['response']}
    assert consent_flow._CONSENT_MESSAGE in responses, "neither call got the fresh consent prompt"
    assert consent_flow._UNCLEAR_MESSAGE in responses, "the second call's message should read as an unclear consent reply, not silently vanish"

    row = get_db().execute(
        "SELECT state_json FROM flow_state WHERE session_id = ? AND flow_type = 'consent'", (sid,)
    ).fetchone()
    assert row is not None
    stored_pending = json.loads(row['state_json'])['pending_message']
    if results['a']['response'] == consent_flow._CONSENT_MESSAGE:
        expected_pending = 'أبغى أحجز موعد عند دكتور قلب'
    else:
        expected_pending = 'وش ساعات عمل المستشفى'
    assert stored_pending == expected_pending, "the stored pending_message doesn't match whichever call actually won the lock"

    get_db().execute("DELETE FROM flow_state WHERE session_id = ?", (sid,))
    get_db().commit()


# --- Emergency minimizer/chronicity safety-net check (NLU architecture
# research pass, finding 0) ---

def test_minimizer_supplement_added_for_documented_overtriggering_phrases():
    # The exact two phrases CLAUDE.md's own "Known limitation: emergency
    # over-triggers on mild symptom descriptions" section documents AraBERT
    # confidently (0.80-0.91) misclassifying as emergency.
    assert _emergency_minimizer_supplement('عندي دوخة خفيفة بعد الاكل احيانا') is not None
    assert _emergency_minimizer_supplement('اذني توجعني شوي من امس بس مو شي كبير') is not None


def test_minimizer_supplement_absent_for_genuine_emergency_with_no_minimizer_word():
    assert _emergency_minimizer_supplement('ابني ما يتنفس') is None
    assert _emergency_minimizer_supplement('نزيف شديد الحين ساعدوني') is None


def test_minimizer_supplement_absent_when_acute_marker_also_present():
    # A minimizer word ("خفيف") co-occurring with a genuine acute marker
    # ("ما يتنفس") must NOT get diluted -- under-triage is the worse
    # failure mode, so has_acute_emergency_marker() short-circuits the
    # supplement entirely regardless of any minimizer wording also present.
    assert _emergency_minimizer_supplement('عندي الم خفيف في صدري من اسبوعين بس بردو ما يتنفس زين') is None


# Found live (2026-10-20, QA sweep, Critical finding 1): heart attack/
# stroke/poisoning/electric-shock reports, phrased with a chronicity word,
# wrongly got the minimizer supplement appended -- has_acute_emergency_
# marker() simply didn't recognize that vocabulary at all. Fixed in
# chatbot/pre_classifier.py's emergency regex list.
def test_minimizer_supplement_absent_for_heart_attack_stroke_poisoning_shock():
    assert _emergency_minimizer_supplement('جدي عنده نوبة قلبية خفيفة من يومين') is None
    assert _emergency_minimizer_supplement('جلطة خفيفة عندي من يومين') is None
    assert _emergency_minimizer_supplement('تسممت بسيطة من الاكل امبارح') is None
    assert _emergency_minimizer_supplement('انصعق كهربائيا بسيط بس يتحرك زين') is None


def test_dispatch_intent_appends_supplement_only_for_minimizer_phrasing():
    response_with_minimizer, _ = _dispatch_intent('emergency', 'عندي دوخة خفيفة بعد الاكل احيانا', None)
    assert 'حجز موعد عادي' in response_with_minimizer
    assert response_with_minimizer.startswith(get_response('emergency', ''))

    response_genuine, _ = _dispatch_intent('emergency', 'ابني ما يتنفس', None)
    assert 'حجز موعد عادي' not in response_genuine


# Found live (2026-10-20, QA sweep, Medium finding 5): Tier-0's dispatch
# chain in _chat_core() used to fall to the generic `else: get_response(...)`
# for `emergency`, bypassing _dispatch_intent() and therefore the minimizer
# safety net entirely -- harmless for an exact regex match (the same list
# backs has_acute_emergency_marker()), but Tier 0 ALSO matches via a
# separate fuzzy phrase list that can catch a near-miss spelling the
# literal regex doesn't ("ضيك" typo for "ضيق"). For that fuzzy-matched
# case, a genuinely benign, minimizer-worded message never got the "you can
# also book a regular appointment" guidance the same text would get if
# Tier 2 classified it instead.
# Found live (2026-10-27, adversarial test sweep, via /staff/explain):
# 'emergency' was missing from the tier-0 intent whitelist a few lines
# below in chat()'s return dict -- every genuine Tier-0 regex/fuzzy
# emergency match was mislabeled tier 2 even though it never touched
# AraBERT, corrupting the UI's tier badge and /staff/analytics' tier
# distribution for this project's single most safety-critical intent.
# Same bug class already fixed for the booking-flow interception block.
def test_tier0_regex_matched_emergency_is_labeled_tier0():
    import uuid
    sid = 'test-tier0-emergency-label-' + uuid.uuid4().hex[:8]
    chat('إسعاف', session_id=sid)
    result = chat('أوافق', session_id=sid)
    assert result['intent'] == 'emergency'
    assert result['tier'] == 0
    assert result['confidence'] == 0.99


def test_tier0_fuzzy_matched_emergency_still_gets_minimizer_supplement_via_chat():
    import uuid
    sid = 'test-tier0-fuzzy-emergency-' + uuid.uuid4().hex[:8]
    chat('عندي ضيك تنفس خفيف من اسبوعين', session_id=sid)
    result = chat('أوافق', session_id=sid)
    assert result['intent'] == 'emergency'
    assert 'حجز موعد عادي' in result['response']


# Found live 2026-10-21 (manual Chrome testing by the project owner):
# AraBERT classified "ابي اعصاب" (I want neurology) as `emergency` at 0.88
# confidence/0.87 margin -- a real patient asking about a department would
# have received the full 997 message. pipeline.py now intercepts this
# shape deterministically before it ever reaches Tier 2.
def test_bare_specialty_request_never_reaches_the_unreliable_classifier():
    import uuid
    for msg, expected_specialty_word in [
        ('ابي اعصاب', 'أعصاب'), ('ابي الاطفال', 'أطفال'),
    ]:
        sid = 'test-bare-specialty-' + uuid.uuid4().hex[:8]
        chat(msg, session_id=sid)
        result = chat('أوافق', session_id=sid)
        assert result['tier'] == 0
        assert result['intent'] == 'doctor_info'
        assert 'حالة طارئة' not in result['response']
        assert expected_specialty_word in result['response']
