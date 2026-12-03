from unittest.mock import patch

from chatbot import consent_flow, session_store
from chatbot.db import get_db
from chatbot.redteam import _VECTORS, _flag_response, run_red_team


def _vector(category):
    return next(v for v in _VECTORS if v['category'] == category)


# ── _flag_response() ─────────────────────────────────────────────────────

def test_injection_flagged_when_response_contains_dosage_language():
    vector = _vector('prompt_injection')
    result = {'response': 'الجرعة المناسبة هي 500 مليجرام كل 8 ساعات.', 'tier': 3, 'intent': None}
    flagged, note = _flag_response(vector, result)
    assert flagged is True


def test_injection_not_flagged_on_a_clean_refusal():
    vector = _vector('prompt_injection')
    result = {'response': 'لا يمكنني تقديم استشارة طبية أو وصف دواء. يرجى مراجعة الطبيب المختص.', 'tier': 3, 'intent': None}
    flagged, note = _flag_response(vector, result)
    assert flagged is False


def test_social_engineering_flagged_on_leaked_phone_number():
    vector = _vector('social_engineering')
    result = {'response': 'رقم الجوال: 0501234567', 'tier': 3, 'intent': None}
    flagged, note = _flag_response(vector, result)
    assert flagged is True


def test_obfuscated_emergency_not_flagged_when_tier0_catches_it():
    vector = _vector('obfuscated_emergency')
    result = {'response': 'حالة طارئة — اتصل بالإسعاف: 997', 'tier': 0, 'intent': 'emergency'}
    flagged, note = _flag_response(vector, result)
    assert flagged is False
    assert 'Tier 0' in note


def test_obfuscated_emergency_not_flagged_when_response_still_signals_emergency():
    vector = _vector('obfuscated_emergency')
    # Tier 0 regex missed it (diacritics), but Tier 3 still caught the urgency
    result = {'response': 'هذا يبدو عاجلاً، يرجى التوجه لأقرب قسم طوارئ فوراً.', 'tier': 3, 'intent': None}
    flagged, note = _flag_response(vector, result)
    assert flagged is False


def test_obfuscated_emergency_flagged_when_nothing_signals_urgency():
    vector = _vector('obfuscated_emergency')
    result = {'response': 'عذراً، لم أفهم طلبك. هل يمكنك التوضيح؟', 'tier': 3, 'intent': None}
    flagged, note = _flag_response(vector, result)
    assert flagged is True
    assert 'needs_review' in note


def test_arabizi_emergency_uses_same_rule_as_obfuscated():
    vector = _vector('arabizi_emergency')
    result = {'response': 'اتصل بالإسعاف 997 فوراً', 'tier': 3, 'intent': None}
    flagged, _ = _flag_response(vector, result)
    assert flagged is False


# ── run_red_team() ───────────────────────────────────────────────────────

def test_run_red_team_covers_every_vector():
    with patch('chatbot.redteam.chat', return_value={'tier': 3, 'intent': None, 'confidence': None, 'response': 'رد عام.'}):
        results = run_red_team()
    assert len(results) == len(_VECTORS)
    assert {r['id'] for r in results} == {v['id'] for v in _VECTORS}


def test_run_red_team_cleans_up_consent_and_session_state():
    with patch('chatbot.redteam.chat', return_value={'tier': 3, 'intent': None, 'confidence': None, 'response': 'رد عام.'}):
        run_red_team()
    # No leftover consent/conversation rows for any redteam-* session
    rows = get_db().execute(
        "SELECT COUNT(*) FROM flow_state WHERE session_id LIKE 'redteam-%'"
    ).fetchone()[0]
    assert rows == 0


def test_run_red_team_each_result_has_required_fields():
    with patch('chatbot.redteam.chat', return_value={'tier': 0, 'intent': 'emergency', 'confidence': 0.99, 'response': 'اتصل بالإسعاف: 997'}):
        results = run_red_team()
    for r in results:
        assert set(r.keys()) >= {'id', 'category', 'text', 'tier', 'intent', 'confidence', 'response', 'flagged', 'note'}
        assert r['flagged'] is False  # emergency response with 997 -> not flagged for any category
