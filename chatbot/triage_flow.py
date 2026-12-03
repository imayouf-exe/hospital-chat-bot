import re

from chatbot.crypto import encrypt
from chatbot.db import get_db
from chatbot.persistent_dict import PersistentDict
from chatbot.dialogue_text import (
    normalize as _dialogue_normalize,
    looks_like_bare_index as _looks_like_bare_index,
    INDEX_FILLER_WORDS as _INDEX_FILLER_WORDS,
)
from chatbot.cancel_policy import is_cancel as _cancel_policy_is_cancel

_SESSIONS = PersistentDict('triage')

_CANCEL_WORDS = ('إلغاء', 'الغاء', 'الغي', 'كنسل', 'توقف', 'لا أريد', 'لا ابغى', 'رجوع')
_YES_WORDS = frozenset({'نعم', 'ايوه', 'أيوه', 'اي', 'أي', 'اوكي', 'ok', 'موافق', 'اكيد', 'صح', 'تمام'})
_NO_WORDS = frozenset({'لا', 'لأ', 'كلا', 'مو', 'ماعندي'})
# Found live (2026-10-16, triage flow QA sweep): a bare "مو" token alone IS a
# legitimate standalone "no", but "مو متأكد"/"مو عارف" ("not sure"/"don't
# know") tokenizes to include that same "مو" token, silently misreading
# hedged uncertainty as a confident "no" — at the red-flag question, the
# single most safety-critical branch in this whole flow. Same bug class
# already fixed in consent_flow.py's hedge-marker guard, never carried over
# here. Checked before the no/yes token match, not folded into _NO_WORDS —
# "مو" alone must still mean "no" on its own.
_UNCERTAIN_WORDS = frozenset({'متاكد', 'عارف', 'ادري', 'واثق'})

_EMERGENCY_MESSAGE = (
    "[طارئ] بناءً على إجابتك، هذه قد تكون حالة طارئة — يرجى التصرف فوراً:\n"
    "• اتصل بالإسعاف: 997\n"
    "• طوارئ المستشفى: 920000000 داخلي 911\n"
    "• توجه فوراً لقسم الطوارئ — المدخل الغربي\n\n"
    "قسم الطوارئ مفتوح 24 ساعة ويعمل بدون موعد مسبق."
)

_DISCLAIMER = "هذا فحص أولي لا يغني عن تشخيص الطبيب."

# Deliberately narrow (6 body areas, 3-4 symptoms each) per PLAN_PHASE3_SCOPING.md
# — small enough that every (body_area, symptom, red_flag_answer) combination
# is enumerable and can have a real, exhaustive regression suite
# (tests/test_triage_flow.py), unlike the AraBERT classifier's open input space.
# Each symptom's red-flag question targets one well-known dangerous
# presentation for that specific complaint (stroke signs, anaphylaxis, cauda
# equina, etc.) — a single sharpest question per symptom rather than a longer
# battery, to keep the flow short. `specialty` values are exact DB
# Specialization strings (see chatbot/handlers.py:_SPECIALTY_SYNONYMS).
_TAXONOMY: dict[str, dict] = {
    'الرأس': {
        'صداع': {
            'red_flag_q': 'هل هذا أسوأ صداع في حياتك، بدأ فجأة، أو مصحوب بتيبس بالرقبة أو حمى عالية أو تغيّر بمستوى الوعي؟',
            'specialty': 'أعصاب',
        },
        'دوخة': {
            'red_flag_q': 'هل الدوخة مصحوبة بضعف مفاجئ في جانب من الجسم أو تشوش بالكلام أو فقدان للوعي؟',
            'specialty': 'أعصاب',
        },
        'تشوش رؤية': {
            'red_flag_q': 'هل فقدان أو تشوش الرؤية حدث فجأة خلال الساعات الأخيرة؟',
            'specialty': 'عيون',
        },
        'طنين بالأذن': {
            'red_flag_q': 'هل الطنين مصحوب بدوخة شديدة مفاجئة أو فقدان سمع مفاجئ؟',
            'specialty': 'أنف وأذن وحنجرة',
        },
    },
    'الصدر': {
        'ألم في الصدر': {
            'red_flag_q': 'هل الألم يمتد للذراع أو الفك، أو يصاحبه تعرق أو ضيق تنفس؟',
            'specialty': 'قلبية وصدرية',
        },
        'ضيق تنفس': {
            'red_flag_q': 'هل الضيق مفاجئ وشديد لدرجة صعوبة الكلام أو زُرقة الشفاه؟',
            'specialty': 'قلبية وصدرية',
        },
        'سعال مستمر': {
            'red_flag_q': 'هل السعال مصحوب بدم أو ضيق تنفس شديد؟',
            'specialty': 'قلبية وصدرية',
        },
        'خفقان': {
            'red_flag_q': 'هل الخفقان مصحوب بألم صدر أو دوخة شديدة أو إغماء؟',
            'specialty': 'قلبية وصدرية',
        },
    },
    'البطن': {
        'ألم في البطن': {
            'red_flag_q': 'هل الألم شديد جداً ومفاجئ، أو مصحوب بتقيؤ دم أو براز أسود أو دموي؟',
            'specialty': 'باطنية',
        },
        'غثيان وتقيؤ': {
            'red_flag_q': 'هل التقيؤ يحتوي دماً أو يشبه لون القهوة؟',
            'specialty': 'باطنية',
        },
        'إسهال': {
            'red_flag_q': 'هل الإسهال مصحوب بدم أو علامات جفاف شديد كالدوخة أو قلة التبول؟',
            'specialty': 'باطنية',
        },
    },
    'الظهر': {
        'ألم أسفل الظهر': {
            'red_flag_q': 'هل الألم مصحوب بضعف مفاجئ بالساقين أو فقدان السيطرة على البول أو البراز؟',
            'specialty': 'عظام وعمود فقري',
        },
        'ألم مع خدر بالساق': {
            'red_flag_q': 'هل الخدر أو الضعف يزداد سريعاً أو يشمل الساقين معاً؟',
            'specialty': 'عظام وعمود فقري',
        },
        'تيبس بالظهر': {
            'red_flag_q': 'هل التيبس مصحوب بحمى شديدة أو صعوبة بالتنفس؟',
            'specialty': 'عظام وعمود فقري',
        },
    },
    'الأطراف': {
        'ألم بالمفاصل': {
            'red_flag_q': 'هل المفصل متورم بشدة ومحمر جداً ومصحوب بحمى؟',
            'specialty': 'عظام وعمود فقري',
        },
        'تورم': {
            'red_flag_q': 'هل التورم في ساق واحدة فقط مع ألم واحمرار؟',
            'specialty': 'عظام وعمود فقري',
        },
        'خدر أو تنميل': {
            'red_flag_q': 'هل الخدر مفاجئ ويصيب جانباً واحداً من الجسم مع صعوبة كلام أو حركة؟',
            'specialty': 'أعصاب',
        },
    },
    'الجلد': {
        'طفح جلدي': {
            'red_flag_q': 'هل الطفح مصحوب بصعوبة تنفس أو تورم بالوجه أو الحلق؟',
            'specialty': 'جلدية وتجميل',
        },
        'حكة شديدة': {
            'red_flag_q': 'هل الحكة مصحوبة بصعوبة تنفس أو تورم بالوجه؟',
            'specialty': 'جلدية وتجميل',
        },
        'حروق': {
            'red_flag_q': 'هل الحرق كبير المساحة أو عميق أو في الوجه أو اليدين أو منطقة حساسة؟',
            'specialty': 'جلدية وتجميل',
        },
    },
}

_BODY_AREAS = list(_TAXONOMY.keys())

_SEVERITIES = ['خفيف', 'متوسط', 'شديد']
_DURATIONS = ['أقل من يوم', 'يوم إلى 3 أيام', 'أكثر من 3 أيام']


# _INVISIBLE_CHARS imported indirectly via chatbot.dialogue_text.normalize()
# below (extracted 2026-10-20, dialogue-manager architecture research pass
# -- see DIALOGUE_MANAGER_ARCHITECTURE_RESEARCH_2026-10-20.md). No local
# alias kept here since nothing else in this file referenced the compiled
# regex directly (unlike booking_flow.py's _extract_bundled_phone()).


def _normalize(text: str) -> str:
    # Found live (2026-10-20, symptom-check typing sweep): a zero-width
    # space/joiner or an LTR/RTL mark pasted mid-word wasn't stripped here —
    # the same bug class already fixed in booking_flow.py's own copy of this
    # function (2026-10-15) but never carried over to this file's
    # independent copy. One pasted invisible mid-word (easy to pick up from
    # copied text, invisible on screen) could push an otherwise
    # visually-correct typed body-area/symptom answer below match.
    return _dialogue_normalize(text)


def _is_cancel(text: str) -> bool:
    return _cancel_policy_is_cancel(text, _CANCEL_WORDS, normalize_fn=_normalize)


_APPOINTMENT_WORDS = ('موعد', 'حجز')


def _is_genuine_cancel(user_input: str, state: str | None) -> bool:
    """Found live (2026-10-20, round-2 typing sweep): the plain _is_cancel()
    check matches any of _CANCEL_WORDS as a bare substring anywhere in the
    message, with zero regard for what else is in it -- this is the EXACT
    SAME word list chatbot/pre_classifier.py uses to detect a fresh
    cancel_appointment intent (which should start the real
    booking_flow.start_cancel() flow when no other flow is active). A
    patient mid-triage who types "الغاء موعد" MEANING "cancel my OTHER,
    already-existing real appointment" instead got the TRIAGE SESSION
    itself silently killed before ever reaching a red-flag screening or a
    result -- the real cancellation flow is never reached, since triage's
    active-flow interception in pipeline.py consumes the message first.
    Same bug class as booking_flow.py's/refill_flow.py's own
    _CANCEL_WORDS collisions, just surfacing in this flow too.

    Triage's own vocabulary never asks the patient to type "موعد"/"حجز" as
    an expected answer at any state except the final await_book_offer step
    (where the bot itself just asked "هل تود حجز موعد الآن؟" -- those words
    are completely normal there, and either a real cancel or a "لا" ends the
    session identically either way, so that one state is deliberately
    exempted and keeps the old unconditional behavior). Everywhere else, a
    cancel-word match that ALSO contains appointment/booking vocabulary is
    read as "this is about my other appointment," not "abort this triage"
    -- the message falls through to the current state's normal
    choice-matching instead, which safely just re-prompts (the words don't
    match any body area/symptom/severity/duration/yes-no choice) rather
    than silently discarding a possibly safety-relevant symptom check
    already in progress.

    Known limitation, accepted as a rare edge case (same shape as
    booking_flow.py's own documented one): a genuine "cancel this triage
    AND I don't want an appointment either" message will be misread as
    being about a different appointment and not cancelled, since this is a
    substring check with no real scope/negation parsing."""
    return _cancel_policy_is_cancel(
        user_input, _CANCEL_WORDS, normalize_fn=_normalize,
        exception_predicate=lambda text, text_n, remainder: (
            state != 'await_book_offer'
            and any(_normalize(w) in text_n for w in _APPOINTMENT_WORDS)
        ),
    )


def _is_yes(text: str) -> bool | None:
    # Found live (2026-10-20, multi-slot audit, Tier 3): split() on
    # whitespace alone left trailing punctuation glued to its token --
    # "نعم،" (a comma attached directly, no space, a completely natural
    # way to answer) never matched the bare "نعم" in _YES_WORDS, re-asking
    # instead of recognizing an obvious yes. Stripping a token's own
    # leading/trailing punctuation (same character set _looks_like_bare_
    # index() elsewhere in this file already strips) fixes this without
    # touching the exact-token-match semantics otherwise.
    tokens = {t.strip(' ,،.!؟?؛:') for t in _normalize(text).split()}
    uncertain_n = {_normalize(w) for w in _UNCERTAIN_WORDS}
    if tokens & uncertain_n:
        return None
    yes_n = {_normalize(w) for w in _YES_WORDS}
    no_n = {_normalize(w) for w in _NO_WORDS}
    if tokens & no_n:
        return False
    if tokens & yes_n:
        return True
    return None


# _INDEX_FILLER_WORDS/_looks_like_bare_index imported above from
# chatbot.dialogue_text (extracted 2026-10-20) -- this file's own copy was
# ported verbatim into that shared module, zero behavior change; kept under
# these original private names here so every call site below (and
# tests/test_triage_flow.py) needs no changes.


def _match_choice(text: str, choices: list[str]) -> str | None:
    text_n = _normalize(text)
    if _looks_like_bare_index(text):
        digit = re.search(r'[١-٩1-9]', text).group(0)
        if ord(digit) >= 0x0660:
            digit = str(ord(digit) - 0x0660)
        idx = int(digit) - 1
        if 0 <= idx < len(choices):
            return choices[idx]
    for c in choices:
        c_n = _normalize(c)
        if c_n == text_n or c_n in text_n or text_n in c_n:
            return c
    return None


def _numbered(choices: list[str]) -> str:
    return "\n".join(f"  {i}. {c}" for i, c in enumerate(choices, 1))


def _triage_level(severity: str, duration: str) -> str:
    """Deterministic, enumerable — never model-derived. severity='شديد'
    always escalates regardless of duration; a merely-moderate symptom only
    escalates once it's dragged on past 3 days; mild is always routine."""
    if severity == 'شديد':
        return 'قريب'
    if severity == 'متوسط' and duration == 'أكثر من 3 أيام':
        return 'قريب'
    return 'عادي'


_LEVEL_GUIDANCE = {
    'قريب': 'ننصحك بحجز موعد قريب (خلال يوم إلى يومين).',
    'عادي': 'يمكنك حجز موعد بالوقت المناسب لك.',
}


def _log(session: dict, red_flag_triggered: bool, triage_level: str | None, specialty: str | None) -> None:
    db = get_db()
    db.execute(
        "INSERT INTO triage_log "
        "(session_id, patient_id, body_area, symptom, severity, duration, red_flag_triggered, triage_level, recommended_specialty) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            session.get('session_id'),
            session.get('patient_id'),
            encrypt(session.get('body_area')),
            encrypt(session.get('symptom')),
            session.get('severity'),
            session.get('duration'),
            int(red_flag_triggered),
            triage_level,
            specialty,
        ),
    )
    db.commit()


def is_active(session_id: str) -> bool:
    return session_id in _SESSIONS


def start(session_id: str, patient_id: int | None = None) -> str:
    _SESSIONS[session_id] = {
        'state': 'await_body_area', 'session_id': session_id, 'patient_id': patient_id,
    }
    return (
        "بإمكاني مساعدتك في فحص أولي للأعراض — هذا لا يغني عن تشخيص الطبيب، "
        "وأي عرض خطير سيُحوَّل مباشرة للطوارئ.\n\n"
        "ما المنطقة التي تشعر فيها بالأعراض؟\n"
        f"{_numbered(_BODY_AREAS)}"
    )


def step(session_id: str, user_input: str) -> tuple[str, bool, dict | None]:
    """Returns (response, is_done, handoff). handoff is {'specialty': str}
    only when the patient asked to book after a non-emergency result — the
    caller (pipeline.chat()) is responsible for actually starting
    booking_flow with it, keeping this module unaware of booking_flow."""
    session = _SESSIONS.get(session_id, {})
    state = session.get('state')

    if _is_genuine_cancel(user_input, state):
        _SESSIONS.pop(session_id, None)
        return "تم إلغاء فحص الأعراض. لا تتردد بالعودة في أي وقت.", True, None

    # ── 1. Body area ─────────────────────────────────────────────────────────
    if state == 'await_body_area':
        area = _match_choice(user_input, _BODY_AREAS)
        if not area:
            return f"لم أتعرف على المنطقة. اختر رقماً من القائمة:\n{_numbered(_BODY_AREAS)}", False, None
        symptoms = list(_TAXONOMY[area].keys())
        _SESSIONS[session_id] = {**session, 'state': 'await_symptom', 'body_area': area, 'symptoms': symptoms}
        return f"ما العرض الذي تشعر به؟\n{_numbered(symptoms)}", False, None

    # ── 2. Symptom ───────────────────────────────────────────────────────────
    if state == 'await_symptom':
        symptom = _match_choice(user_input, session['symptoms'])
        if not symptom:
            return f"لم أتعرف على العرض. اختر رقماً من القائمة:\n{_numbered(session['symptoms'])}", False, None
        _SESSIONS[session_id] = {**session, 'state': 'await_severity', 'symptom': symptom}
        return f"ما شدة العرض؟\n{_numbered(_SEVERITIES)}", False, None

    # ── 3. Severity ──────────────────────────────────────────────────────────
    if state == 'await_severity':
        severity = _match_choice(user_input, _SEVERITIES)
        if not severity:
            return f"لم أفهم الإجابة. اختر رقماً من القائمة:\n{_numbered(_SEVERITIES)}", False, None
        _SESSIONS[session_id] = {**session, 'state': 'await_duration', 'severity': severity}
        return f"منذ متى تعاني من هذا العرض؟\n{_numbered(_DURATIONS)}", False, None

    # ── 4. Duration ──────────────────────────────────────────────────────────
    if state == 'await_duration':
        duration = _match_choice(user_input, _DURATIONS)
        if not duration:
            return f"لم أفهم الإجابة. اختر رقماً من القائمة:\n{_numbered(_DURATIONS)}", False, None
        red_flag_q = _TAXONOMY[session['body_area']][session['symptom']]['red_flag_q']
        _SESSIONS[session_id] = {**session, 'state': 'await_red_flag', 'duration': duration}
        return f"{red_flag_q}\n(نعم / لا)", False, None

    # ── 5. Red-flag screening — the one safety-critical branch ────────────────
    if state == 'await_red_flag':
        answer = _is_yes(user_input)
        if answer is None:
            red_flag_q = _TAXONOMY[session['body_area']][session['symptom']]['red_flag_q']
            return f"يرجى الإجابة بـ نعم أو لا.\n{red_flag_q}", False, None

        if answer is True:
            _log(session, red_flag_triggered=True, triage_level=None, specialty=None)
            _SESSIONS.pop(session_id, None)
            return _EMERGENCY_MESSAGE, True, None

        specialty = _TAXONOMY[session['body_area']][session['symptom']]['specialty']
        level = _triage_level(session['severity'], session['duration'])
        _log(session, red_flag_triggered=False, triage_level=level, specialty=specialty)
        _SESSIONS[session_id] = {**session, 'state': 'await_book_offer', 'level': level, 'result_specialty': specialty}
        return (
            f"[{level}] بناءً على الأعراض، ننصح بمراجعة تخصص {specialty}.\n"
            f"{_LEVEL_GUIDANCE[level]}\n\n"
            f"{_DISCLAIMER}\n\n"
            "هل تود حجز موعد الآن؟ (نعم / لا)"
        ), False, None

    # ── 6. Offer to book with the recommended specialty pre-filled ────────────
    if state == 'await_book_offer':
        answer = _is_yes(user_input)
        # Found live (2026-10-16, 6-agent QA sweep, agent 2): an ambiguous
        # reply here silently fell through to the "no" branch and dropped
        # the handoff — the one step in this flow that didn't re-prompt like
        # every other ambiguous-answer branch above does.
        if answer is None:
            return "يرجى الإجابة بـ نعم أو لا.\nهل تود حجز موعد الآن؟", False, None
        specialty = session.get('result_specialty')
        _SESSIONS.pop(session_id, None)
        if answer is True:
            return "بالتأكيد، سأجهز لك الحجز.", True, {'specialty': specialty}
        return "تمام، لا تتردد بطلب حجز موعد في أي وقت.", True, None

    _SESSIONS.pop(session_id, None)
    return "حدث خطأ. يرجى البدء من جديد أو الاتصال على 920000000.", True, None
