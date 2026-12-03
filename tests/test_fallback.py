import os
from unittest.mock import MagicMock, patch
import pytest
from chatbot.fallback import (
    _grounding_check, _is_known_doctor, _is_known_doctor_en,
    _DOCTOR_MENTION, _DOCTOR_MENTION_EN, _call_gemini_with_retry,
    _is_english, get_fallback_response, _build_context,
)

_MOCK_DOCTORS = [
    {'Doctor_Name': 'د. أحمد الشمري', 'Doctor_Name_EN': 'Dr. Ahmed Al-Shammari', 'Specialization': 'أطفال'},
    {'Doctor_Name': 'د. سارة القحطاني', 'Doctor_Name_EN': 'Dr. Sarah Al-Qahtani', 'Specialization': 'نساء وتوليد'},
]


def test_real_doctor_name_passes_through_unchanged():
    resp = 'يمكنك مراجعة د. أحمد الشمري غداً في العيادة.'
    assert _grounding_check(resp, _MOCK_DOCTORS) == resp


def test_fake_doctor_name_gets_replaced():
    resp = 'يمكنك مراجعة د. فلان الوهمي غداً في العيادة.'
    assert _grounding_check(resp, _MOCK_DOCTORS) != resp


def test_no_doctor_mention_passes_through_unchanged():
    resp = 'المستشفى مفتوح من الساعة 8 صباحاً حتى 4 مساءً.'
    assert _grounding_check(resp, _MOCK_DOCTORS) == resp


def test_word_glue_false_positive_regression():
    # regression: \s* (zero-or-more) after "د" used to let it glue onto the
    # rest of its own word, so any د-prefixed word ("دقيقة") followed by
    # another word (e.g. "دقيقة واحدة") was misdetected as a doctor mention
    resp = 'يرجى الانتظار دقيقة واحدة، المستشفى مفتوح من الساعة 8.'
    assert _DOCTOR_MENTION.findall(resp) == []
    assert _grounding_check(resp, _MOCK_DOCTORS) == resp


def test_word_boundary_regression():
    # regression: without a \b anchor, the "د" at the tail of "بعد" could
    # start a false match
    resp = 'بعد يومين الاثنين سيكون متاحاً'
    assert _DOCTOR_MENTION.findall(resp) == []


def test_over_capture_regression():
    # regression: an earlier version of the pattern could swallow an extra
    # trailing word into the captured "name", dragging down the fuzzy-match
    # ratio against the real 2-word doctor names in the DB
    assert _DOCTOR_MENTION.findall('راجع د. أحمد الشمري غداً') == ['د. أحمد الشمري']


def test_is_known_doctor_fuzzy_match():
    assert _is_known_doctor('د. أحمد الشمري', _MOCK_DOCTORS) is True
    assert _is_known_doctor('د. فلان الوهمي', _MOCK_DOCTORS) is False


def test_shared_surname_different_given_name_blocked():
    # "سعد الشمري" vs real "أحمد الشمري" scores 0.76 on whole-string fuzzy
    # match alone (clears the old 0.75-only floor) despite being a different
    # person sharing only the surname — must now be blocked.
    assert _is_known_doctor('د. سعد الشمري', _MOCK_DOCTORS) is False


def test_shared_given_name_different_surname_blocked():
    # "أحمد العمري" vs real "أحمد الشمري" scores 0.91 on whole-string fuzzy
    # match alone (well past the old 0.75-only floor) despite being a
    # different person sharing only the given name — must now be blocked.
    assert _is_known_doctor('د. أحمد العمري', _MOCK_DOCTORS) is False


def test_retry_succeeds_after_one_transient_failure():
    client = MagicMock()
    client.models.generate_content.side_effect = [Exception('503 UNAVAILABLE'), 'ok-response']
    with patch('chatbot.fallback.time.sleep'):
        result = _call_gemini_with_retry(client, 'gemini-3.6-flash', 'prompt', 'system', max_retries=1, backoff_seconds=0)
    assert result == 'ok-response'
    assert client.models.generate_content.call_count == 2


def test_retry_raises_after_exhausting_attempts():
    client = MagicMock()
    client.models.generate_content.side_effect = Exception('still down')
    with patch('chatbot.fallback.time.sleep'):
        with pytest.raises(Exception, match='still down'):
            _call_gemini_with_retry(client, 'gemini-3.6-flash', 'prompt', 'system', max_retries=1, backoff_seconds=0)
    assert client.models.generate_content.call_count == 2


def test_real_english_doctor_name_passes_through_unchanged():
    resp = 'You can see Dr. Ahmed Al-Shammari on Sundays.'
    assert _grounding_check(resp, _MOCK_DOCTORS) == resp


def test_fake_english_doctor_name_gets_replaced():
    resp = 'You can see Dr. John Smith on Sundays.'
    assert _grounding_check(resp, _MOCK_DOCTORS) != resp


def test_mixed_arabic_and_english_one_fake_still_blocks():
    resp = 'راجع د. أحمد الشمري أو Dr. John Smith.'
    assert _grounding_check(resp, _MOCK_DOCTORS) != resp


def test_is_known_doctor_en_fuzzy_match():
    assert _is_known_doctor_en('Dr. Ahmed Al-Shammari', _MOCK_DOCTORS) is True
    assert _is_known_doctor_en('Dr. John Smith', _MOCK_DOCTORS) is False


def test_english_mention_regex_no_false_positive_on_generic_text():
    assert _DOCTOR_MENTION_EN.findall('The pharmacy is open 24 hours a day.') == []


# Found live (2026-10-16, 6-agent QA sweep, agent 5): grounding check only
# recognized the "د." abbreviation, letting "الدكتور X"/"دكتور X"/"طبيب X"
# phrasing bypass it entirely.
def test_real_doctor_via_aldoctor_phrasing_passes_through():
    resp = 'يمكنك مراجعة الدكتور أحمد الشمري غداً.'
    assert _grounding_check(resp, _MOCK_DOCTORS) == resp


def test_fake_doctor_via_doctor_phrasing_blocked():
    resp = 'يمكنك مراجعة دكتور زين العابدين الغامدي غداً.'
    assert _grounding_check(resp, _MOCK_DOCTORS) != resp


def test_fake_doctor_via_tabib_phrasing_blocked():
    resp = 'راجع طبيب خالد المطيري في أقرب وقت.'
    assert _grounding_check(resp, _MOCK_DOCTORS) != resp


def test_doctor_prefix_regex_does_not_truncate_to_katur_regression():
    # regression: an earlier alternation order let the bare-"د" alternative
    # match the first letter of "دكتور" itself, truncating the stripped
    # candidate to "كتور ..." instead of the real name/specialty tokens.
    resp = 'يفضل مراجعة دكتور نساء وتوليد للمتابعة.'
    assert _grounding_check(resp, _MOCK_DOCTORS) == resp


def test_specialty_reference_not_blocked():
    assert _grounding_check('ننصحك بمراجعة طبيب أطفال في أقرب وقت.', _MOCK_DOCTORS) == \
        'ننصحك بمراجعة طبيب أطفال في أقرب وقت.'


def test_generic_doctor_reference_not_blocked():
    resp = 'يرجى مراجعة الطبيب المختص لمزيد من التفاصيل.'
    assert _grounding_check(resp, _MOCK_DOCTORS) == resp
    resp2 = 'الطبيب المناوب اليوم متاح في الطوارئ.'
    assert _grounding_check(resp2, _MOCK_DOCTORS) == resp2


# Found live (2026-10-16, 6-agent QA sweep, agent 5): Tier-3 error/
# unavailable messages were hardcoded Arabic, unreadable to a non-Arabic
# user exactly when something already went wrong.
def test_is_english_detects_latin_only_text():
    assert _is_english('Hello, I need help') is True
    assert _is_english('مرحبا كيف حالك') is False
    assert _is_english('Dr. Ahmed مرحبا') is False
    assert _is_english('12345') is False


def test_fake_english_doctor_blocked_message_is_english():
    resp = 'You can see Dr. John Smith on Sundays.'
    result = _grounding_check(resp, _MOCK_DOCTORS)
    assert result != resp
    assert 'Sorry' in result


def test_fake_arabic_doctor_blocked_message_is_arabic():
    resp = 'يمكنك مراجعة دكتور زين العابدين الغامدي غداً.'
    result = _grounding_check(resp, _MOCK_DOCTORS)
    assert result != resp
    assert 'عذراً' in result


def test_missing_api_key_returns_english_message_for_english_input():
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop('GEMINI_API_KEY', None)
        result = get_fallback_response('Hello, I need help')
    assert 'Sorry' in result
    assert 'عذراً' not in result


def test_missing_api_key_returns_arabic_message_for_arabic_input():
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop('GEMINI_API_KEY', None)
        result = get_fallback_response('مرحبا أحتاج مساعدة')
    assert 'عذراً' in result


# Added 2026-10-29 (RAG improvement pass): Tier 3 previously had zero
# visibility into the FAQ table -- these test _build_context()'s new
# faq_semantic_context() wiring in isolation (mocked, not the real
# embedding model/DB) rather than the full get_fallback_response() ->
# Gemini round trip, which nothing in this file mocks yet.
def test_build_context_includes_relevant_faq_when_matches_found():
    fake_matches = [
        {'id': 1, 'question': 'وش مواعيد الزيارة', 'answer': 'من 4 إلى 8 مساءً يومياً.', 'similarity': 0.81},
    ]
    with patch('chatbot.fallback.faq_semantic_context', return_value=fake_matches):
        context_str, _ = _build_context('متى أقدر أزور مريض عندكم؟')
    assert 'أسئلة شائعة ذات صلة محتملة' in context_str
    assert 'وش مواعيد الزيارة' in context_str
    assert 'من 4 إلى 8 مساءً يومياً' in context_str


def test_build_context_omits_faq_section_when_no_matches():
    with patch('chatbot.fallback.faq_semantic_context', return_value=[]):
        context_str, _ = _build_context('سؤال غريب جداً')
    assert 'أسئلة شائعة ذات صلة محتملة' not in context_str


def test_build_context_skips_faq_lookup_entirely_for_empty_user_input():
    # _build_context() is called with no argument in a couple of contexts
    # historically (default ''); must not call the (real, slow) embedding
    # lookup at all in that case, not just return no matches from it.
    with patch('chatbot.fallback.faq_semantic_context') as mock_faq:
        context_str, _ = _build_context()
    mock_faq.assert_not_called()
    assert 'أسئلة شائعة ذات صلة محتملة' not in context_str
