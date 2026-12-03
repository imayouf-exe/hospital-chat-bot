import re

from chatbot.persistent_dict import PersistentDict
from chatbot.dialogue_text import (
    normalize as _dialogue_normalize,
    looks_like_bare_index as _looks_like_bare_index,
    INDEX_FILLER_WORDS as _INDEX_FILLER_WORDS,
)
from chatbot.cancel_policy import is_cancel as _cancel_policy_is_cancel

_DISAMBIG_SESSIONS = PersistentDict('disambiguation')

_CANCEL_WORDS = ('إلغاء', 'الغاء', 'الغي', 'كنسل', 'توقف', 'لا أريد', 'لا ابغى', 'رجوع')

# Found live (2026-10-20, dialogue-flow research pass): booking_flow.py/
# triage_flow.py's own _normalize() strip zero-width characters -- this
# file's independent copy never got that fix ported over, so a zero-width
# character pasted mid-word into a cancel reply (or, less likely but
# possible, right next to a numeric index) could silently defeat the match.
# Now handled via chatbot.dialogue_text.normalize() (extracted 2026-10-20)
# -- no local _INVISIBLE_CHARS alias kept, since nothing else in this file
# referenced the compiled regex directly.

# Short, patient-facing Arabic label per intent — used only to phrase the
# "did you mean X or Y?" question, not the actual response to either choice
# (that still goes through the normal chatbot.handlers/flow dispatch).
_INTENT_LABELS: dict[str, str] = {
    'billing_payment': 'التكلفة والفواتير',
    'blood_donation': 'التبرع بالدم',
    'book_appointment': 'حجز موعد جديد',
    'cancel_appointment': 'إلغاء أو تعديل موعد',
    'check_booking': 'الاستفسار عن حجز موجود',
    'complaint': 'تقديم شكوى',
    'department_info': 'معلومات عن قسم أو موقعه',
    'doctor_info': 'معلومات عن طبيب أو تخصص',
    'emergency': 'حالة طارئة',
    'goodbye': 'إنهاء المحادثة',
    'greeting': 'بداية المحادثة',
    'home_care': 'الرعاية المنزلية',
    'human_escalation': 'التحدث مع موظف',
    'insurance_info': 'التأمين الطبي',
    'lab_results': 'نتائج التحاليل أو الفحوصات',
    'patient_records': 'السجلات والتقارير الطبية',
    'prescription_info': 'الوصفات الطبية والأدوية',
    'second_opinion': 'رأي طبي ثاني',
    'visitor_info': 'أوقات وقواعد الزيارة',
    'wait_time': 'وقت الانتظار',
    'working_hours': 'مواعيد وأوقات الدوام',
}


def _normalize(text: str) -> str:
    return _dialogue_normalize(text)


def _is_cancel(text: str) -> bool:
    return _cancel_policy_is_cancel(text, _CANCEL_WORDS, normalize_fn=_normalize)


# _INDEX_FILLER_WORDS/_looks_like_bare_index imported above from
# chatbot.dialogue_text (extracted 2026-10-20) -- this file's own copy was
# ported verbatim into that shared module, zero behavior change; kept
# under these original private names here so every call site below needs
# no changes.


def is_disambiguation_active(session_id: str) -> bool:
    return session_id in _DISAMBIG_SESSIONS


def get_original_input(session_id: str) -> str | None:
    """Peeks at the original ambiguous message stored by start(), without
    popping the session (step() does that). Found live (2026-10-20,
    multi-slot audit): start() already stored this, but nothing ever read
    it back — pipeline.py always dispatched a resolved intent using the
    short index-pick reply itself ('1') as if it were the full message, so
    a specialty+doctor+day/time bundled into the original ambiguous
    question was silently discarded the instant the patient picked a
    numbered option. Currently dormant in production (zero margin-only-
    rejection cases across all 384 known benchmark phrases per CLAUDE.md)
    but fixed now before it becomes a live landmine for a future retrain
    that starts producing confident two-way ties. Called by pipeline.py
    BEFORE step(), since step() itself pops the session."""
    session = _DISAMBIG_SESSIONS.get(session_id)
    return session.get('original_input') if session else None


def start(session_id: str, candidates: list[str], original_input: str) -> str:
    """candidates: [top-1 intent, runner-up intent], in that order."""
    _DISAMBIG_SESSIONS[session_id] = {
        'candidates': candidates,
        'original_input': original_input,
    }
    lines = ['ما قصدك بالضبط؟']
    for i, intent in enumerate(candidates, 1):
        lines.append(f"{i}) {_INTENT_LABELS.get(intent, intent)}")
    lines.append('اكتب رقم الخيار، أو أعد صياغة سؤالك.')
    return '\n'.join(lines)


def step(session_id: str, user_input: str) -> tuple[str | None, str | None]:
    """Returns (terminal_response, resolved_intent).

    Exactly one of the two is meaningful at a time:
    - resolved_intent set: the caller should dispatch this intent normally
      (same path a direct Tier-2 accept would take).
    - terminal_response set: send this text back as-is, nothing more to do.
    - both None: the user didn't pick a number and didn't cancel — the state
      is already cleared, so the caller should re-run the full pipeline on
      user_input as if the disambiguation prompt had never been asked.
    """
    session = _DISAMBIG_SESSIONS.pop(session_id, None)
    if not session:
        return 'حدث خطأ، يرجى إعادة صياغة سؤالك.', None

    if _is_cancel(user_input):
        return 'تم الإلغاء. تفضل بطرح سؤالك من جديد.', None

    candidates = session['candidates']
    if _looks_like_bare_index(user_input):
        digit = re.search(r'[١-٩1-9]', user_input).group(0)
        if ord(digit) >= 0x0660:
            digit = str(ord(digit) - 0x0660)
        idx = int(digit) - 1
        if 0 <= idx < len(candidates):
            return None, candidates[idx]

    return None, None
