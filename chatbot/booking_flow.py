import random
import re
import sqlite3
from datetime import date, timedelta
from difflib import SequenceMatcher
from chatbot.db import get_db, fresh_read, day_in_range, normalize_phone, is_valid_saudi_mobile
from chatbot.handlers import _SPECIALTY_SYNONYMS
from chatbot.persistent_dict import PersistentDict
from chatbot.dialogue_text import (
    INVISIBLE_CHARS as _INVISIBLE_CHARS,
    normalize as _dialogue_normalize,
    looks_like_bare_index as _looks_like_bare_index,
    INDEX_FILLER_WORDS as _INDEX_FILLER_WORDS,
)
from chatbot.cancel_policy import is_cancel as _cancel_policy_is_cancel

_SESSIONS = PersistentDict('booking')


class SlotTakenError(Exception):
    """Raised by _save_booking() when idx_booking_slot's unique constraint
    rejects the insert — someone else booked the identical slot in the gap
    between the await_time availability check and this insert."""


class BookingCodeExhaustedError(Exception):
    """Raised by _generate_booking_code() when 20 random tries over the
    5-digit space all collided — at real demo-scale data volume this should
    essentially never happen, but previously surfaced as an uncaught bare
    RuntimeError all the way up through _save_booking() -> step() -> api/app.py,
    producing a raw 500 instead of the graceful Arabic error every other
    failure mode in this flow gets."""

# Found live (2026-10-20, dialogue-flow research pass): "رجوع" is
# deliberately NOT in this list, unlike every other flow in this project
# (triage_flow.py/refill_flow.py/disambiguation_flow.py/consent_flow.py
# all still treat it as a full cancel). Correcting a one-step mistake
# used to mean either a same-turn reject-and-redirect within the CURRENT
# slot (see _is_genuine_cancel()/_redirect_remainder() below), or
# cancelling the entire booking and starting over from await_specialty --
# there was no way to just back up one step. This flow was picked for
# that new meaning (not the others) because it has by far the most steps
# to lose progress from -- see _BACK_WORDS/_go_back_one_step() below.
# Known, deliberate inconsistency with the other flows, not an oversight;
# redefining this word project-wide was judged too large a change to
# make in one pass.
_CANCEL_WORDS = ('إلغاء', 'الغاء', 'الغي', 'كنسل', 'توقف', 'لا أريد', 'لا ابغى')
_BACK_WORDS = ('رجوع',)

_ARABIC_DAYS: dict[str, int] = {
    'الأحد': 7,   'أحد': 7,
    'الاثنين': 1, 'اثنين': 1, 'الأتنين': 1,
    'الثلاثاء': 2,'ثلاثاء': 2,
    'الأربعاء': 3,'أربعاء': 3,'الاربعاء': 3,
    'الخميس': 4,  'خميس': 4,
    'الجمعة': 5,  'جمعة': 5,
    'السبت': 6,   'سبت': 6,
}


# _INVISIBLE_CHARS/_INDEX_FILLER_WORDS/_looks_like_bare_index imported above
# from chatbot.dialogue_text (extracted 2026-10-20, dialogue-manager
# architecture research pass -- see DIALOGUE_MANAGER_ARCHITECTURE_RESEARCH_
# 2026-10-20.md) -- kept under their original private names here so no
# other call site in this file (or tests/test_booking_flow.py) needs to
# change.


def _normalize(text: str) -> str:
    # Found live (2026-10-15, adversarial-input subagent review): a zero-
    # width space/joiner or an LTR/RTL mark pasted mid-word wasn't stripped
    # here, surviving into every SequenceMatcher/substring comparison below
    # and potentially pushing an otherwise visually-correct typed answer
    # below match threshold. Also collapses a pasted multi-line answer
    # (e.g. a day name on one line, trailing text on the next) down to
    # single spaces -- an embedded newline otherwise just rides along as an
    # ordinary character. `collapse_whitespace=True` is this flow's own
    # distinguishing behavior versus the other 4 flows' copies -- see
    # chatbot/dialogue_text.py:normalize()'s own docstring.
    return _dialogue_normalize(text, collapse_whitespace=True)


def _is_cancel(text: str) -> bool:
    return _cancel_policy_is_cancel(text, _CANCEL_WORDS, normalize_fn=_normalize)


# Desire-expressing words/verbs already used elsewhere in this file's own
# trigger-phrase detection (_detect_specialty_mention's callers, the
# pre_classifier's book_appointment patterns) -- reused here, not
# redefined, as the signal that a cancel-word match is actually a
# "reject X, I want Y instead" redirect rather than a genuine cancel.
_DESIRE_WORDS = ('أبغى', 'ابغى', 'بغيت', 'ودي', 'اريد', 'أريد', 'حاب', 'أسوي', 'اسوي')


def _is_genuine_cancel(user_input: str) -> bool:
    """Found live (2026-10-20, free-text exploration of the booking-
    creation flow): step()'s own _is_cancel() check matches ANY of
    _CANCEL_WORDS as a bare substring anywhere in the message, with no
    regard for what else is in it -- "لا أريد الاثنين، ابغى يوم الثلاثاء"
    (a perfectly natural way to reject one day and name a different one)
    silently discarded the "ابغى يوم الثلاثاء" redirect entirely and
    cancelled the WHOLE booking, losing the specialty/doctor already
    chosen. The exact same bundled-field-discard bug this session has
    fixed repeatedly elsewhere in this file (day+time, doctor+day+time,
    specialty+doctor...), just surfacing through a cancel-word false
    positive instead of a missed extraction. Narrowed for THIS flow's own
    escape hatch only (step()'s call site below) -- when a cancel-word
    match is immediately followed by a desire word later in the same
    message, treat it as a correction/redirect, not a cancellation, and
    let the normal per-state handling (which already opportunistically
    extracts a bundled day/time) use the rest of the message instead.
    Deliberately NOT applied to _is_cancel() itself or to cancel_step()'s
    identical-looking check a few lines below -- that flow has no "new day"
    concept to redirect to, cancelling a cancellation request is already
    its own explicit "تم التراجع" path, and it's owned by a different
    pass through this codebase.
    Known limitation, accepted as a rare edge case: a genuine cancel that
    happens to contain a NEGATED desire word later ("إلغاء الحجز، ما أبغى
    شي" -- cancel it, I don't want anything [else]) will incorrectly be
    read as a redirect and not cancelled, since this is a substring check
    with no real negation-scope parsing. The common "reject X, want Y"
    correction this fixes is a far more frequent real phrasing than that
    double-negation edge case."""
    return _cancel_policy_is_cancel(
        user_input, _CANCEL_WORDS, normalize_fn=_normalize,
        exception_predicate=lambda text, text_n, remainder: any(
            _normalize(d) in remainder for d in _DESIRE_WORDS
        ),
    )


def _redirect_remainder(text: str) -> str | None:
    """Pairs with _is_genuine_cancel(): once a cancel-word+redirect message
    ("لا أريد الاثنين، ابغى يوم الثلاثاء") is recognized as a correction
    rather than a cancellation, the day/time still needs to be parsed from
    the RIGHT half of the message -- otherwise _parse_day()'s substring
    scan finds whichever day name appears FIRST, which in this exact
    phrasing shape is the REJECTED day ("الاثنين"), not the one actually
    wanted ("الثلاثاء") -- silently booking the wrong day with no visible
    sign anything went wrong, found live immediately after fixing the
    cancellation false-positive above. Returns the normalized text
    starting right after the desire word that follows a cancel-word match,
    or None when no such redirect pattern is present -- callers must fall
    back to the original text unchanged in that case, so an ordinary
    message's behavior is completely unaffected. Returns already-normalized
    text (not a raw-text slice) deliberately: mapping a normalized-text
    match index back onto raw-text offsets isn't reliable when the two
    differ in length (stripped zero-width characters, collapsed whitespace
    runs), and every caller here (_parse_day, _looks_like_time,
    _extract_time_phrase) either normalizes its input itself or only
    scans for digits/time-words that the alef/ة/zero-width normalization
    never touches, so handing them pre-normalized text changes nothing
    about how they match."""
    if not _is_cancel(text):
        return None
    text_n = _normalize(text)
    best_idx = None
    for w in _CANCEL_WORDS:
        wn = _normalize(w)
        cidx = text_n.find(wn)
        if cidx == -1:
            continue
        remainder = text_n[cidx + len(wn):]
        for d in _DESIRE_WORDS:
            dn = _normalize(d)
            didx = remainder.find(dn)
            if didx != -1:
                real_idx = cidx + len(wn) + didx + len(dn)
                if best_idx is None or real_idx < best_idx:
                    best_idx = real_idx
    return text_n[best_idx:] if best_idx is not None else None


def _is_back(text: str) -> bool:
    text_n = _normalize(text)
    return any(_normalize(w) in text_n for w in _BACK_WORDS)


# Maps the CURRENT state to the state "رجوع" should return to.
# await_specialty has no entry -- there's no earlier step in this flow,
# so step() handles that case itself (falls through to a full cancel,
# the closest sensible meaning for "go back" at the very first step).
_PREVIOUS_STATE = {
    'await_doctor': 'await_specialty',
    'await_day': 'await_doctor',
    'await_time': 'await_day',
    'await_phone': 'await_time',
}


def _go_back_one_step(session_id: str, session: dict, state: str) -> tuple[str, bool, dict | None] | None:
    """Found live (2026-10-20, dialogue-flow research pass): rebuilds the
    session for whichever state _PREVIOUS_STATE maps `state` back to, and
    returns that state's own normal re-prompt (mirroring the exact wording
    each state already uses when reached the regular way, so going back
    looks identical to having never answered the later step at all).
    Returns None when `state` has no mapped previous step, so the caller
    can fall through to its own handling."""
    prev_state = _PREVIOUS_STATE.get(state)
    if prev_state is None:
        return None

    if prev_state == 'await_specialty':
        specialties = [
            r['Specialization'] for r in get_db().execute(
                "SELECT DISTINCT Specialization FROM doctor "
                "WHERE Specialization != 'طوارئ وحوادث' AND Is_Active = 1 ORDER BY Specialization"
            ).fetchall()
        ]
        _SESSIONS[session_id] = {
            'state': 'await_specialty', 'specialties': specialties,
            'patient_id': session.get('patient_id'),
        }
        sp_list = "\n".join(f"  {i}. {s}" for i, s in enumerate(specialties, 1))
        return f"تمام، رجعناك خطوة للخلف.\nالتخصصات المتاحة:\n{sp_list}\n\nما التخصص الذي تحتاجه؟", False, None

    if prev_state == 'await_doctor':
        doctors = session['doctors']
        next_session = {k: v for k, v in session.items() if k not in ('doctor', 'preferred_date', 'preferred_day')}
        next_session['state'] = 'await_doctor'
        _SESSIONS[session_id] = next_session
        lines = [f"تمام، رجعناك خطوة للخلف.\nالأطباء المتاحون في {session['specialty']}:\n"]
        for i, d in enumerate(doctors, 1):
            lines.append(f"  {i}. {d['Doctor_Name']}\n     الأيام: {d['Available_Days']} | {d['Available_Hours']}")
        lines.append("\nاختر الطبيب برقمه أو اسمه.")
        return "\n".join(lines), False, None

    if prev_state == 'await_day':
        doctor = session['doctor']
        next_session = {
            k: v for k, v in session.items()
            if k not in ('preferred_date', 'preferred_day', 'preferred_time')
        }
        next_session['state'] = 'await_day'
        _SESSIONS[session_id] = next_session
        return (
            f"تمام، رجعناك خطوة للخلف.\n"
            f"الأيام المتاحة: {doctor['Available_Days']}\n"
            f"الأوقات: {doctor['Available_Hours']}\n\n"
            "ما اليوم المفضل لديك؟"
        ), False, None

    if prev_state == 'await_time':
        next_session = {k: v for k, v in session.items() if k != 'preferred_time'}
        next_session['state'] = 'await_time'
        _SESSIONS[session_id] = next_session
        return "تمام، رجعناك خطوة للخلف.\nما الوقت المناسب لك؟", False, None

    return None


_TIME_WORDS = ('صباح', 'ظهر', 'عصر', 'مساء', 'مغرب', 'ليل', 'فجر')


def _looks_like_time(text: str) -> bool:
    return bool(re.search(r'\d', text)) or any(w in text for w in _TIME_WORDS)


_TIME_PHRASE_RE = re.compile(
    # Longer alternatives first, bare ص/م last — regex alternation takes the
    # FIRST matching alternative at a position, not the longest, so "مساءً"
    # must be tried before bare "م" or it'd only ever match the "م" and
    # truncate there. Optional "ال" prefix handles the natural phrasing
    # "العصر"/"المساء"/"الصبح" (_TIME_WORDS elsewhere matches these the same
    # way, via bare substring containment rather than a prefix-aware regex).
    r'\d{1,2}(?::\d{2})?\s*(?:ال)?(?:صباح[اً]?|ظهر[اً]?|عصر[اً]?|مساء[اً]?|مغرب[اً]?|ليل[اً]?|فجر[اً]?|صبح|ص|م)?'
)


def _extract_time_phrase(text: str) -> str | None:
    """Pulls just the time-shaped substring out of a longer message (e.g.
    the time portion of a combined day+time answer like "الخميس الساعة 4
    العصر") instead of handing the whole thing to _parse_clock(). This
    matters beyond tidiness: _parse_clock()'s AM/PM detection does a bare
    'م' search across whatever text it's given, and "الخميس"/"الجمعة"
    themselves contain a bare 'م' — passing the full combined string would
    silently force a PM reading on a Thursday/Friday appointment even when
    no AM/PM word was actually given. Narrowing to just the digit's
    immediate neighborhood keeps day-name text out of that check entirely."""
    m = _TIME_PHRASE_RE.search(text)
    return m.group(0).strip() if m else None


def _parse_clock(text: str) -> tuple[int, int] | None:
    """Parses a single clock time like '8:00 ص', '1:00 م', or '2 العصر' into
    a 24h (hour, minute) pair. Returns None if no digit is found — callers
    treat that as 'can't validate', not 'invalid', so wording this doesn't
    recognize never blocks a booking it can't actually check."""
    m = re.search(r'(\d{1,2})(?::(\d{2}))?', text)
    if not m:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    # Found live (2026-10-15, adversarial-input subagent review): nothing
    # bounded `hour`/`minute` before this point — "25:00 م" silently wrapped
    # via `% 24` below into a plausible-looking 13:00 (one PM), and "13:99"
    # carried a minute of 99 straight into every downstream minute-math
    # (_time_in_range's range check, _canonical_time_key's dedup key),
    # treating obvious garbage as if it were a real, specific time instead
    # of failing to parse it. A genuinely unparseable minute/hour is
    # equivalent to no digit at all — same "can't validate" meaning as the
    # `if not m` case above, not "valid but weird".
    if minute > 59 or hour > 23:
        return None
    is_pm = bool(re.search(r'م|مساء|عصر|ظهر|مغرب|ليل', text)) and 'صباح' not in text
    if is_pm and hour != 12:
        hour += 12
    elif not is_pm and hour == 12:
        hour = 0
    return hour % 24, minute


def _clock_out_of_bounds(text: str) -> bool:
    """True when text contains digits shaped like a deliberate clock-time
    attempt (an hour, optionally with :MM) that's out of real-world bounds
    — "25:00", "13:99" — as opposed to text with no clock-shaped digits at
    all (e.g. "العصر"). _parse_clock() alone can't distinguish these: both
    return None, and await_time's caller must treat them oppositely — "no
    time info to validate" falls back to accepting (never block what can't
    be evaluated), but "clearly attempted a specific time and got it
    wrong" should re-prompt, not silently wave through."""
    m = re.search(r'(\d{1,2})(?::(\d{2}))?', text)
    if not m:
        return False
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    return hour > 23 or minute > 59


def _parse_hours_range(hours: str) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Parses a doctor's Available_Hours string like '8:00 ص — 1:00 م' into
    ((start_h, start_m), (end_h, end_m)). Returns None for '24 ساعة' or
    anything this can't confidently split into two clock times — callers
    skip the range check rather than guess."""
    if 'ساعة' in hours:
        return None
    parts = re.split(r'[—–-]', hours)
    if len(parts) != 2:
        return None
    start, end = _parse_clock(parts[0]), _parse_clock(parts[1])
    if start is None or end is None:
        return None
    return start, end


def _time_in_range(preferred_time: str, hours: str) -> bool:
    """True if preferred_time falls within the doctor's Available_Hours, or
    if either side couldn't be confidently parsed — a parse failure must
    never block a booking it can't actually evaluate."""
    clock = _parse_clock(preferred_time)
    hours_range = _parse_hours_range(hours)
    if clock is None or hours_range is None:
        return True
    (start_h, start_m), (end_h, end_m) = hours_range
    start = start_h * 60 + start_m
    end = end_h * 60 + end_m
    requested = clock[0] * 60 + clock[1]
    return start <= requested <= end


def _parse_day(text: str) -> tuple[str | None, str]:
    """Returns (YYYY-MM-DD or None, Arabic label for display)."""
    today = date.today()
    # Found live (2026-10-16, dialect QA sweep): this used to do raw,
    # un-normalized substring checks — "الاحد" (no hamza, a very common way
    # to type it on a phone keyboard) never matched "الأحد"/"أحد" in
    # _ARABIC_DAYS, and "باكر" (Najdi/Gulf "tomorrow") never matched the
    # 'بكر' substring check at all (the inserted alef breaks the substring).
    # Normalizing first, the same way _match_specialty/_match_doctor already
    # do, fixes every hamza/alef variant at once instead of special-casing
    # individual spellings.
    text_n = _normalize(text)
    # "بعد بكرة"/"بعد غد" (day after tomorrow) must be checked BEFORE the
    # plain tomorrow check below — 'بكر' is a substring of 'بكرة' (normalized
    # 'بكره'), so without this a day-after-tomorrow answer silently resolved
    # to tomorrow instead, one full day off with no indication to the user.
    if re.search(r'بعد\s*(غد|بكره?|باكر)', text_n):
        return (today + timedelta(days=2)).isoformat(), 'بعد غد'
    if any(w in text_n for w in ('غد', 'بكر', 'باكر')):
        return (today + timedelta(days=1)).isoformat(), 'غداً'
    if 'اليوم' in text_n:
        return today.isoformat(), 'اليوم'
    for name, iso_wd in _ARABIC_DAYS.items():
        if _normalize(name) in text_n:
            diff = iso_wd - today.isoweekday()
            if diff <= 0:
                diff += 7
            return (today + timedelta(days=diff)).isoformat(), name
    return None, text.strip()


# _INDEX_FILLER_WORDS/_looks_like_bare_index imported above from
# chatbot.dialogue_text (extracted 2026-10-20) -- this file's own copy was
# ported verbatim into that shared module, zero behavior change; kept under
# these original private names here so every call site below (and
# tests/test_booking_flow.py) needs no changes.


def _match_specialty(text: str, specialties: list[str]) -> str | None:
    if _looks_like_bare_index(text):
        digit = re.search(r'[١-٩1-9]', text).group(0)
        if ord(digit) >= 0x0660:
            digit = str(ord(digit) - 0x0660)
        idx = int(digit) - 1
        if 0 <= idx < len(specialties):
            return specialties[idx]
    # Found live (2026-10-16, dialect QA sweep): colloquial specialty
    # phrasing ("دكتور قلب", "دكتورة نسائية") resolved fine when it appeared
    # in the booking TRIGGER message (via _detect_specialty_mention's
    # synonym-map scan below) but failed here at the explicit
    # await_specialty step, which only ever did substring/fuzzy matching —
    # the same colloquial phrase succeeded or failed purely based on WHEN
    # the patient said it. _detect_specialty_mention is defined further
    # down this module but Python resolves module-level names at call time,
    # not definition order, so this is safe.
    synonym_match = _detect_specialty_mention(text, specialties)
    if synonym_match:
        return synonym_match
    text_n = _normalize(text)
    for sp in specialties:
        sp_n = _normalize(sp)
        if sp_n in text_n or text_n in sp_n:
            return sp
    best = max(specialties, key=lambda s: SequenceMatcher(None, text_n, _normalize(s)).ratio())
    if SequenceMatcher(None, text_n, _normalize(best)).ratio() >= 0.70:
        return best
    return None


def _detect_specialty_mention(text: str, specialties: list[str]) -> str | None:
    """Pulls a specialty out of a longer free-text trigger message (e.g.
    "ابغى احجز عند دكتور قلب اليوم") rather than requiring the whole input
    to BE the specialty answer, unlike _match_specialty above (built for
    the await_specialty step, where the reply is expected to be just the
    specialty). Reuses handlers.py's specialty synonym map and ال-stripped
    token scan — the same specialty word resolves the same way whether it
    shows up in a doctor_info question or a booking trigger message."""
    text_n = _normalize(text)
    for token in text_n.split():
        root = token[2:] if token.startswith('ال') and len(token) > 3 else token
        for key in (root, token):
            candidate = _SPECIALTY_SYNONYMS.get(key)
            if candidate and candidate in specialties:
                return candidate
    for sp in specialties:
        sp_n = _normalize(sp)
        if any(w in text_n for w in sp_n.split() if len(w) > 2):
            return sp
    return None


# Normalized at definition time (not just at comparison time) so these stay
# in sync with whatever _normalize() does to the tokens they're compared
# against below -- e.g. 'ابغى' normalizes to 'ابغي' (ى→ي), so the raw
# un-normalized spelling would never actually match a normalized token.
_SPECIALTY_REQUEST_DESIRE_WORDS = tuple(_normalize(w) for w in (
    'ابي', 'أبي', 'ابغى', 'أبغى', 'بغيت', 'ودي', 'اريد', 'أريد', 'حاب', 'حابه', 'حابة',
))
_SPECIALTY_REQUEST_FILLER_WORDS = tuple(_normalize(w) for w in (
    'دكتور', 'طبيب', 'دكتورة', 'طبيبة', 'عيادة', 'قسم', 'تخصص', 'في', 'عند',
))


def detect_bare_specialty_request(text: str, specialties: list[str]) -> str | None:
    """Found live 2026-10-21 (manual Chrome testing by the project owner):
    AraBERT is demonstrably unreliable on a short, bare "[desire word] +
    [specialty name]" message with no verb and no other context -- e.g.
    "ابي الاطفال" classified `home_care` (0.59 confidence, clears the
    gate), and far worse, "ابي اعصاب" classified `emergency` at 0.88
    confidence/0.87 margin, triggering the real 997 message for a patient
    who just wants to know about the neurology department. Model-fragility
    on short inputs is already an extensively-documented, hard-to-retrain-
    away weakness throughout this project's history (the whole v1.13
    saga) -- the fix here is the same kind of deterministic pre-Tier-2
    safety net Tier 0's regex already is for `emergency` itself: catch this
    exact narrow shape before it ever reaches the unreliable classifier.

    Deliberately narrower than _detect_specialty_mention (which pulls a
    specialty out of a LONGER message, e.g. a booking trigger) -- this
    requires the ENTIRE message to be accounted for by a desire word, a
    filler word (دكتور/طبيب/قسم/...), or the matched specialty's own
    name/synonym, so a message that mentions a specialty only in passing
    while actually asking something else ("متى يفتح قسم الاطفال" -- when
    does pediatrics open) is correctly NOT caught here and continues to
    whichever tier actually handles that other intent (`working_hours`,
    in that example)."""
    text_n = _normalize(text)
    tokens = text_n.split()
    if not tokens or len(tokens) > 5:
        return None
    matched = _detect_specialty_mention(text, specialties)
    if not matched:
        return None
    matched_tokens = set(_normalize(matched).split())
    for token in tokens:
        if token in _SPECIALTY_REQUEST_DESIRE_WORDS or token in _SPECIALTY_REQUEST_FILLER_WORDS:
            continue
        if token in matched_tokens:
            continue
        root = token[2:] if token.startswith('ال') and len(token) > 3 else token
        if root in matched_tokens:
            continue
        if _SPECIALTY_SYNONYMS.get(root) == matched or _SPECIALTY_SYNONYMS.get(token) == matched:
            continue
        if any(len(token) > 2 and len(w) > 2 and (token in w or w in token) for w in matched_tokens):
            continue
        return None
    return matched


_DOCTOR_QUESTION_STATES = ('await_day', 'await_time', 'await_phone')
_DOCTOR_QUESTION_MARKERS = tuple(_normalize(m) for m in (
    'من هو', 'من هي', 'من الدكتور', 'من الطبيب', 'مين',
))


def _looks_like_doctor_question(text: str, doctor_name: str) -> bool:
    """Deliberately narrow and deterministic -- a question marker plus
    doctor-related wording, not a general off-topic/NLU classifier.
    Anything broader than this one specific case ("who is this doctor
    you just assigned me") is out of scope for this fix."""
    text_n = _normalize(text)
    if any(m in text_n for m in _DOCTOR_QUESTION_MARKERS):
        return True
    name_n = _normalize(doctor_name)
    name_tokens = [t for t in name_n.split() if len(t) > 2 and t not in ('د', 'دكتور', 'دكتوره')]
    tokens = text_n.split()
    if 'من' in tokens and any(
        len(t) > 2 and any(nt in t or t in nt for nt in name_tokens) for t in tokens
    ):
        return True
    return False


_STATE_REPROMPTS = {
    'await_day': "اكتب اسم اليوم (مثال: الأحد) أو 'غداً' أو 'اليوم'.",
    'await_time': 'ما الوقت المناسب لك؟',
    'await_phone': 'ما رقم جوالك؟',
}


def _maybe_answer_doctor_question(session: dict, state: str, user_input: str) -> str | None:
    doctor = session.get('doctor')
    if not doctor or not _looks_like_doctor_question(user_input, doctor['Doctor_Name']):
        return None
    specialty = session.get('specialty', '')
    answer = (
        doctor['Doctor_Name'] + (f" — {specialty}" if specialty else '') + ".\n"
        f"الأيام المتاحة: {doctor['Available_Days']}\n"
        f"الأوقات: {doctor['Available_Hours']}"
    )
    reprompt = _STATE_REPROMPTS.get(state, '')
    return answer + (f"\n\n{reprompt}" if reprompt else '')


_SPECIALTY_SWITCH_STATES = ('await_doctor', 'await_day', 'await_time', 'await_phone')


def _maybe_switch_specialty(session_id: str, session: dict, user_input: str) -> tuple[str, bool, dict | None] | None:
    """Found live 2026-10-21 (manual Chrome exploratory testing, confirmed
    at all four states that already have a specialty chosen). Two
    phrasings, checked in order of how strong the "switch" signal is:

    1. A genuine reject+redirect pattern (_redirect_remainder() returning
       non-None, e.g. "لا ابغى اطفال ابغى قلب") naming a DIFFERENT specialty
       in the remainder -- the strong signal, since _redirect_remainder()
       itself already proved this is a correction, not an ordinary answer.
       Restarts with trigger_text=redirect_remainder so any day/time/phone
       bundled into the same message (the more severe variant found right
       after the first fix: "...ابغى قلب يوم الاحد الساعة 10" silently kept
       booking the OLD specialty's doctor for the extracted day/time) gets
       picked up by the same specialty->doctor->day/time->phone
       bundled-extraction logic every other booking trigger already uses.
    2. A bare specialty mention with no reject/redirect wording at all
       ("قلب" typed alone) -- the weaker signal, so detect_bare_specialty_
       request()'s strictness (every token in the message must be
       accounted for) is what keeps this from misfiring on an ordinary
       failed answer that merely happens to mention a specialty in passing.

    Returns a (response, is_done, booking) tuple to return directly from
    step(), or None if this message isn't a specialty switch at all --
    callers must fall through to their own normal per-state handling in
    that case."""
    specialties = bookable_specialties()
    redirect_remainder = _redirect_remainder(user_input)
    if redirect_remainder is not None:
        new_specialty = _detect_specialty_mention(redirect_remainder, specialties)
        if new_specialty and new_specialty != session.get('specialty'):
            return start(
                session_id, session.get('patient_id'),
                preferred_specialty=new_specialty, trigger_text=redirect_remainder,
            ), False, None
        return None

    new_specialty = detect_bare_specialty_request(user_input, specialties)
    if new_specialty and new_specialty != session.get('specialty'):
        return start(session_id, session.get('patient_id'), preferred_specialty=new_specialty), False, None
    return None


def _match_doctor(text: str, doctors: list[dict]) -> dict | None:
    if _looks_like_bare_index(text):
        digit = re.search(r'[١-٩1-9]', text).group(0)
        if ord(digit) >= 0x0660:
            digit = str(ord(digit) - 0x0660)
        idx = int(digit) - 1
        if 0 <= idx < len(doctors):
            return doctors[idx]
    text_n = _normalize(text)
    for d in doctors:
        name_n = _normalize(d['Doctor_Name'].replace('د. ', '').replace('د.', ''))
        if name_n in text_n or any(p in text_n for p in name_n.split() if len(p) > 2):
            return d
    return None


def _advance_past_doctor_choice(
    session_id: str, session: dict, doctor: dict, user_input: str,
) -> tuple[str, bool, dict | None]:
    """Shared by await_specialty (when a doctor name is ALSO bundled into
    the same message as the specialty — e.g. "دكتور سلطان القرني باطنية")
    and await_doctor's own explicit doctor-selection step. Opportunistically
    extracts a day (and, if also present, a time) bundled into the exact
    same message as the doctor choice, same philosophy as await_day's own
    day+time extraction below: any failure (no day given, day given but not
    worked by this doctor, time given but invalid) falls through to the
    normal separate day prompt instead of blocking on the doctor choice the
    patient already successfully gave."""
    preferred_date, preferred_day = _parse_day(user_input)
    day_given = not (preferred_date is None and preferred_day == user_input.strip())
    if day_given:
        if not _has_day(doctor['Available_Days'], preferred_day, preferred_date):
            _SESSIONS[session_id] = {**session, 'state': 'await_day', 'doctor': doctor}
            return (
                f"اخترت {doctor['Doctor_Name']}.\n"
                f"عذراً، {doctor['Doctor_Name']} غير متاح يوم {preferred_day}. "
                f"الأيام المتاحة: {doctor['Available_Days']}. اختر يوماً آخر."
            ), False, None

        if _looks_like_time(user_input):
            candidate_time = _extract_time_phrase(user_input)
            if (
                candidate_time
                and not _clock_out_of_bounds(candidate_time)
                and _time_in_range(candidate_time, doctor['Available_Hours'])
                and _check_slot_available(doctor['Doctor_ID'], preferred_date, candidate_time)
            ):
                next_session = {
                    **session, 'doctor': doctor,
                    'preferred_date': preferred_date, 'preferred_day': preferred_day,
                    'preferred_time': candidate_time,
                }
                # Found live (2026-10-20, multi-slot audit, Tier 3): a
                # phone number bundled alongside doctor+day+time here
                # ("سلطان يوم الاثنين الساعة 11 صباحاً جوالي 0501234567")
                # was never looked at, the same gap as await_day's own
                # (now fixed above) -- this helper is shared by three call
                # sites (await_specialty, await_doctor, start()'s
                # trigger_text path), so fixing it here closes all three
                # at once instead of three separate copies.
                candidate_phone = _extract_bundled_phone(user_input)
                if candidate_phone:
                    return _finalize_booking(session_id, next_session, candidate_phone)
                _SESSIONS[session_id] = {**next_session, 'state': 'await_phone'}
                return (
                    f"اخترت {doctor['Doctor_Name']}.\n"
                    f"تم تحديد {preferred_day} الساعة {candidate_time}.\n"
                    "ممتاز! ما رقم جوالك؟"
                ), False, None

        _SESSIONS[session_id] = {
            **session, 'state': 'await_time', 'doctor': doctor,
            'preferred_date': preferred_date, 'preferred_day': preferred_day,
        }
        return (
            f"اخترت {doctor['Doctor_Name']}.\n"
            f"تم تحديد {preferred_day}.\n"
            "جيد! ما الوقت المناسب لك؟"
        ), False, None

    _SESSIONS[session_id] = {**session, 'state': 'await_day', 'doctor': doctor}
    return (
        f"اخترت {doctor['Doctor_Name']}.\n"
        f"الأيام المتاحة: {doctor['Available_Days']}\n"
        f"الأوقات: {doctor['Available_Hours']}\n\n"
        "ما اليوم المفضل لديك؟"
    ), False, None


def _canonical_time_key(preferred_time: str) -> str:
    """Canonical 'HH:MM' (24h) form of a typed time, used anywhere two
    bookings' times need to be compared for real-world equality rather than
    string equality — "10 صباحا", "10:00 ص", and the Arabic-Indic "١٠:٠٠ ص"
    all parse to the identical key. Falls back to the normalized raw string
    when unparseable (e.g. "العصر", "24 ساعة"), so two un-parseable inputs
    still only collide if they're the literal same text — never blocks a
    time it can't confidently evaluate, same philosophy as _time_in_range."""
    clock = _parse_clock(preferred_time)
    if clock is None:
        return _normalize(preferred_time)
    hour, minute = clock
    return f"{hour:02d}:{minute:02d}"


def _check_slot_available(doctor_id: int, preferred_date, preferred_time: str) -> bool:
    time_key = _canonical_time_key(preferred_time)
    db = fresh_read()
    try:
        if preferred_date:
            count = db.execute(
                "SELECT COUNT(*) FROM chatbot_booking "
                "WHERE doctor_id = ? AND preferred_date = ? AND preferred_time_key = ? AND status != 'ملغي'",
                (doctor_id, preferred_date, time_key),
            ).fetchone()[0]
        else:
            count = db.execute(
                "SELECT COUNT(*) FROM chatbot_booking "
                "WHERE doctor_id = ? AND preferred_time_key = ? AND status != 'ملغي'",
                (doctor_id, time_key),
            ).fetchone()[0]
    finally:
        db.close()
    return count == 0


_ISO_TO_CANONICAL_DAY = {
    7: 'الأحد', 1: 'الاثنين', 2: 'الثلاثاء', 3: 'الأربعاء',
    4: 'الخميس', 5: 'الجمعة', 6: 'السبت',
}


def _has_day(available_days: str, day: str, preferred_date: str | None = None) -> bool:
    # Found live (2026-10-15 Playwright typing sweep): 'غداً'/'اليوم' are
    # not weekday names, so _ARABIC_DAYS.get(day) always missed for them,
    # falling through to the lenient substring check below -- which checks
    # for the literal word "غدا"/"اليوم" inside the doctor's schedule text,
    # something that string can never contain. 'غداً' booking requests were
    # therefore ALWAYS rejected as "not available", regardless of what
    # weekday tomorrow actually was -- even though the bot's own re-prompt
    # explicitly advertises 'غداً'/'اليوم' as valid answers. preferred_date
    # (the real ISO date _parse_day() already resolved 'غداً'/'اليوم' to)
    # fixes this at the root: derive the actual calendar weekday from it
    # and check that, the same way a literal weekday name's own date would
    # resolve to itself.
    if preferred_date:
        canonical = _ISO_TO_CANONICAL_DAY.get(date.fromisoformat(preferred_date).isoweekday())
        if canonical:
            return day_in_range(available_days, canonical)
    # `day` may be a recognized weekday (any spelling in _ARABIC_DAYS) or a
    # non-day label with no preferred_date to resolve it — fall back to a
    # lenient substring check for labels that aren't weekdays at all.
    canonical = _ISO_TO_CANONICAL_DAY.get(_ARABIC_DAYS.get(day))
    if canonical:
        return day_in_range(available_days, canonical)
    if not available_days:
        return True
    day_n = _normalize(day)
    return day_n in _normalize(available_days) or day.replace('ال', '') in available_days


def _slot_unavailable_response(
    doctor: dict, specialty: str, preferred_day: str, preferred_date, preferred_time: str,
) -> str:
    """Shared by both the await_time pre-check and _save_booking()'s
    SlotTakenError catch (the race-condition path) — one consistent 'this
    slot just became unavailable' message instead of two."""
    alt = _find_alt_doctors(specialty, preferred_day, preferred_date, preferred_time, doctor['Doctor_ID'])
    if alt:
        lines = [
            f"عذراً، {doctor['Doctor_Name']} لديه حجز في هذا الوقت.",
            "أطباء متاحون في نفس الوقت:\n",
        ]
        for i, d in enumerate(alt, 1):
            lines.append(f"  {i}. {d['Doctor_Name']}  |  {d['Available_Hours']}")
        lines.append("\nاكتب 'حجز موعد' للبدء من جديد.")
        return "\n".join(lines)
    return (
        f"عذراً، {doctor['Doctor_Name']} لديه حجز في هذا الوقت ولا يوجد بديل متاح.\n"
        "جرب وقتاً آخر أو اتصل على 920000000."
    )


def _find_alt_doctors(specialty: str, preferred_day: str, preferred_date, preferred_time: str, exclude_id: int) -> list[dict]:
    rows = get_db().execute(
        "SELECT Doctor_ID, Doctor_Name, Available_Days, Available_Hours "
        "FROM doctor WHERE Specialization = ? AND Doctor_ID != ? AND Is_Active = 1",
        (specialty, exclude_id),
    ).fetchall()

    available = []
    for r in rows:
        d = dict(r)
        if not _has_day(d['Available_Days'], preferred_day, preferred_date):
            continue
        if not _check_slot_available(d['Doctor_ID'], preferred_date, preferred_time):
            continue
        available.append(d)
    return available


def _ensure_table():
    # chatbot_booking's schema now lives in chatbot/db.py:_ensure_chatbot_booking_table(),
    # run automatically by get_db() — kept as a thin wrapper so existing
    # call sites (below, and tests/test_booking_flow.py) don't need to change.
    get_db()


def _generate_booking_code(db) -> str:
    for _ in range(20):
        code = f"{random.randint(0, 99999):05d}"
        if not db.execute("SELECT 1 FROM chatbot_booking WHERE booking_code = ?", (code,)).fetchone():
            return code
    raise BookingCodeExhaustedError("could not generate a unique booking_code")


def _save_booking(session: dict) -> str:
    _ensure_table()
    db = get_db()
    doctor = session['doctor']
    booking_code = _generate_booking_code(db)
    try:
        db.execute(
            "INSERT INTO chatbot_booking "
            "(patient_name, patient_phone, doctor_id, doctor_name, specialty, preferred_date, preferred_day, preferred_time, preferred_time_key, booking_code, patient_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session.get('patient_name'),
                session.get('patient_phone'),
                doctor.get('Doctor_ID'),
                doctor['Doctor_Name'],
                session.get('specialty'),
                session.get('preferred_date'),
                session.get('preferred_day'),
                session.get('preferred_time'),
                _canonical_time_key(session.get('preferred_time', '')),
                booking_code,
                session.get('patient_id'),
            ),
        )
    except sqlite3.IntegrityError as e:
        # SQLite's message names the constrained columns, not the index —
        # 'chatbot_booking.doctor_id' only appears here for idx_booking_slot
        # (booking_code's own unique index doesn't touch doctor_id).
        if 'chatbot_booking.doctor_id' not in str(e):
            raise
        db.rollback()
        raise SlotTakenError from e
    db.commit()
    return booking_code


# ── Booking lookup (check existing bookings by phone) ────────────────────────
# Shared by lookup_step() and cancel_step() below — both list a phone's
# bookings the same "most recent first, capped" way.

# Found live (2026-10-20, typing-driven QA sweep): lookup_step()'s and
# cancel_step()'s phone-collecting steps both hand the ENTIRE message to
# normalize_phone(), which strips all non-digits and concatenates every
# digit run it finds — a message bundling a phone number with a remembered
# booking_code (plausible, since the bot shows the patient their code at
# booking-confirmation time, e.g. "رقم جوالي 0501234567 ورقم حجزي 04213")
# merged both into one garbage digit string and got rejected as an invalid
# phone, even though the phone itself was perfectly valid. A booking_code is
# always exactly 5 digits (_generate_booking_code()'s f"{...:05d}") — too
# short to ever match this 9-or-10-digit shape — so there's no real
# ambiguity between the two fields once isolated this way.
_PHONE_SUBSTRING_RE = re.compile(r'[0٠]?[5٥][0-9٠-٩]{8}')


def _extract_bundled_phone(text: str) -> str | None:
    """Pulls a Saudi-mobile-shaped substring out of a longer message instead
    of handing the whole thing to normalize_phone(), which has no way to
    tell which digits belong to which field once every digit run in the
    message is concatenated together. Deliberately only a FALLBACK — callers
    try the existing whole-message normalize_phone() first and only reach
    here if that failed, so an already-correctly-formatted single number
    (international '+966...'/'00966...' prefix, Eastern-Arabic digits) keeps
    going through the real, already-tested normalize_phone() pipeline
    unchanged; this only ever kicks in for the extra bundled-field case that
    pipeline was never meant to handle. Returns None (never blocks what it
    can't confidently isolate) if no phone-shaped substring validates."""
    text = _INVISIBLE_CHARS.sub('', text)
    for m in _PHONE_SUBSTRING_RE.finditer(text):
        candidate = normalize_phone(m.group(0))
        if is_valid_saudi_mobile(candidate):
            return candidate
    return None


_LIST_LIMIT = 15

_LOOKUP = PersistentDict('booking_lookup')


def is_lookup_active(session_id: str) -> bool:
    return session_id in _LOOKUP


def start_lookup(session_id: str) -> str:
    _LOOKUP[session_id] = True
    return "أدخل رقم جوالك وسأعرض لك حجوزاتك:"


def lookup_step(session_id: str, user_input: str) -> tuple[str, bool]:
    # Found live (2026-10-20, dialogue-flow research pass): this was the
    # one multi-turn flow in the whole codebase with NO escape hatch at
    # all -- every other flow's own step() checks _is_cancel() first, but
    # this one went straight to phone validation, so a patient who started
    # a lookup by mistake (or just wants to back out) had no way out
    # except typing a valid phone number anyway. Mirrors cancel_step()'s
    # own cancel check, right above.
    if _is_cancel(user_input):
        _LOOKUP.pop(session_id, None)
        return "تم إلغاء الاستعلام. لا تتردد بالعودة في أي وقت.", True

    # Found live (2026-10-16, QA sweep): this used to pop _LOOKUP
    # unconditionally before even validating the phone, so an invalid
    # format silently ended the flow — the very next message (even a
    # perfectly valid phone) was treated as a brand-new, flow-less message
    # instead of the retry the user clearly intended. cancel_step() already
    # gets this right (only pops on an actual terminal outcome); mirrored
    # here.
    phone = normalize_phone(user_input)
    if not is_valid_saudi_mobile(phone):
        phone = _extract_bundled_phone(user_input) or phone
    if not is_valid_saudi_mobile(phone):
        return "رقم الجوال غير صحيح. مثال: 0501234567", False

    _LOOKUP.pop(session_id, None)
    db = get_db()
    # Found live (2026-10-16, real-data QA sweep): a 6th+ booking under one
    # phone was silently excluded by a bare LIMIT 5 — the header still said
    # "حجوزاتك المسجلة (5)" as if that were the true, complete total, so a
    # patient with more bookings than the cap had no way to even know one
    # was missing, let alone see it. _LIST_LIMIT raised from 5 to a more
    # realistic cap, and the header now says so honestly whenever the real
    # total exceeds what's shown, instead of asserting a wrong exact count.
    total = db.execute(
        "SELECT COUNT(*) FROM chatbot_booking WHERE patient_phone = ?", (phone,)
    ).fetchone()[0]
    rows = db.execute(
        "SELECT booking_code, doctor_name, specialty, preferred_day, preferred_date, status, created_at "
        "FROM chatbot_booking WHERE patient_phone = ? ORDER BY created_at DESC LIMIT ?",
        (phone, _LIST_LIMIT),
    ).fetchall()

    if not rows:
        return f"لا توجد حجوزات مسجلة للرقم {phone}.", True

    if total > len(rows):
        header = f"آخر {len(rows)} حجوزات من أصل {total} (الأحدث أولاً):\n"
    else:
        header = f"حجوزاتك المسجلة ({len(rows)}):\n"
    lines = [header]
    for r in rows:
        # booking_code, not the raw row id -- the id is the same internal
        # sequential value the /booking/lookup HTTP endpoint deliberately
        # stops exposing (see the IDOR fix in CLAUDE.md's Flask API section).
        # This chat-based lookup is self-scoped by phone so showing the raw
        # id here was never itself an IDOR, but it quoted a number the
        # patient can't actually use anywhere else (every other surface —
        # the booking confirmation, /booking/lookup, staff dashboard —
        # speaks booking_code).
        lines.append(
            f"رقم الحجز: #{r['booking_code']}\n"
            f"   الطبيب: {r['doctor_name']} — {r['specialty']}\n"
            f"   اليوم: {r['preferred_day']} ({r['preferred_date']})\n"
            f"   الحالة: {r['status']}"
        )
    return "\n\n".join(lines), True


# ── Cancellation sessions ─────────────────────────────────────────────────────
# Mirrors lookup/refill's phone -> list -> pick shape. Found missing entirely
# (2026-10-15, subagent-driven data-integrity review): cancel_appointment was
# a pure static informational reply (handlers.py) that never touched
# chatbot_booking at all -- nothing anywhere in the codebase ever wrote
# status='ملغي', so a "cancelled" slot was permanently unavailable forever
# (every availability check excludes status != 'ملغي') despite the bot
# telling patients they could cancel.
_CANCEL = PersistentDict('booking_cancel')


def is_cancel_active(session_id: str) -> bool:
    return session_id in _CANCEL


def start_cancel(session_id: str) -> str:
    _CANCEL[session_id] = True
    return "أدخل رقم جوالك وسأعرض لك حجوزاتك القابلة للإلغاء:"


def _cancel_booking(booking_code: str) -> None:
    db = get_db()
    db.execute("UPDATE chatbot_booking SET status = 'ملغي' WHERE booking_code = ?", (booking_code,))
    db.commit()


def cancel_step(session_id: str, user_input: str) -> tuple[str, bool]:
    if _is_cancel(user_input):
        _CANCEL.pop(session_id, None)
        return "تم التراجع عن طلب الإلغاء.", True

    state = _CANCEL.get(session_id)

    # ── 1. Phone number -> list of this phone's pending bookings ─────────────
    if state is True:
        phone = normalize_phone(user_input)
        if not is_valid_saudi_mobile(phone):
            phone = _extract_bundled_phone(user_input) or phone
        if not is_valid_saudi_mobile(phone):
            return "رقم الجوال غير صحيح. مثال: 0501234567", False

        db = get_db()
        # Found live (2026-10-16, real-data QA sweep): a 6th+ pending
        # booking under one phone was silently excluded by a bare LIMIT 5 —
        # worse than just hidden, it was completely unreachable here even by
        # typing its real booking_code directly, since the candidate match
        # below only ever checks against this capped list. _LIST_LIMIT
        # raised from 5 to a more realistic cap (shared with lookup_step),
        # and the count is now honest whenever the real total exceeds it.
        total = db.execute(
            "SELECT COUNT(*) FROM chatbot_booking WHERE patient_phone = ? AND status = 'معلق'",
            (phone,),
        ).fetchone()[0]
        rows = [
            dict(r) for r in db.execute(
                "SELECT booking_code, doctor_name, specialty, preferred_day, preferred_date "
                "FROM chatbot_booking WHERE patient_phone = ? AND status = 'معلق' "
                "ORDER BY created_at DESC LIMIT ?",
                (phone, _LIST_LIMIT),
            ).fetchall()
        ]
        if not rows:
            _CANCEL.pop(session_id, None)
            return f"لا توجد حجوزات قابلة للإلغاء للرقم {phone}.", True

        # Exactly one pending booking -- no need to make the patient name
        # which one, same spirit as the rest of this flow staying low-friction.
        if len(rows) == 1 and total == 1:
            r = rows[0]
            _cancel_booking(r['booking_code'])
            _CANCEL.pop(session_id, None)
            return (
                f"تم إلغاء حجزك مع {r['doctor_name']} ({r['specialty']})، "
                f"يوم {r['preferred_day']} ({r['preferred_date']})."
            ), True

        if total > len(rows):
            header = f"لديك {total} حجوزات قابلة للإلغاء. إليك آخر {len(rows)}، اكتب رقم الحجز الذي تريد إلغاءه:\n"
        else:
            header = f"لديك {len(rows)} حجوزات قابلة للإلغاء. اكتب رقم الحجز الذي تريد إلغاءه:\n"
        lines = [header]
        for r in rows:
            lines.append(f"  #{r['booking_code']} — {r['doctor_name']} ({r['specialty']})، {r['preferred_day']} ({r['preferred_date']})")
        _CANCEL[session_id] = rows
        return "\n".join(lines), False

    # ── 2. Pick which booking_code to cancel ─────────────────────────────────
    candidates = state
    digits = normalize_phone(user_input)
    match = next((r for r in candidates if r['booking_code'] == digits), None)
    if not match:
        # Found live (2026-10-20): bundling the remembered booking_code with
        # the phone number again ("رقم حجزي 13438 وجوالي 0509998877" — a
        # plausible reply, since the patient just typed that exact phone
        # number one turn ago) merges both into one digit string via the
        # exact-match above, matching no real candidate even though the
        # code itself was given correctly. A booking_code is always exactly
        # 5 digits, fixed width, so every 5-digit window of the
        # concatenated string is checked against THIS session's real
        # candidates — never a blind guess at "any 5-digit run," only ever
        # accepts one that's an actual candidate's own code.
        match = next(
            (r for i in range(len(digits) - 4)
             for r in candidates if r['booking_code'] == digits[i:i + 5]),
            None,
        )
    if not match:
        return "لم أتعرف على رقم الحجز. اكتب رقم الحجز كما ظهر في القائمة (مثال: 04213).", False

    _cancel_booking(match['booking_code'])
    _CANCEL.pop(session_id, None)
    return (
        f"تم إلغاء حجزك مع {match['doctor_name']} ({match['specialty']})، "
        f"يوم {match['preferred_day']} ({match['preferred_date']})."
    ), True


# ── Booking creation sessions ─────────────────────────────────────────────────
def is_active(session_id: str) -> bool:
    return session_id in _SESSIONS


def _finalize_booking(session_id: str, session: dict, phone: str) -> tuple[str, bool, dict | None]:
    """Shared by await_phone (the normal last step) and await_time's own
    opportunistic bundled-phone fast path (a phone number given in the same
    message as the time) -- saves the booking and builds the confirmation
    response/structured booking dict identically either way, so there's one
    copy of this logic instead of two drifting apart."""
    _SESSIONS[session_id] = {**session, 'patient_phone': phone}
    doctor = session['doctor']
    try:
        booking_code = _save_booking(_SESSIONS[session_id])
    except SlotTakenError:
        response = _slot_unavailable_response(
            doctor, session['specialty'], session.get('preferred_day', ''),
            session.get('preferred_date'), session.get('preferred_time', ''),
        )
        _SESSIONS.pop(session_id, None)
        return response, True, None
    except BookingCodeExhaustedError:
        _SESSIONS.pop(session_id, None)
        return (
            "عذراً، حدث خطأ تقني أثناء تسجيل حجزك. يرجى المحاولة مرة أخرى "
            "أو الاتصال على 920000000 لإتمام الحجز."
        ), True, None

    day_label   = session.get('preferred_day', '—')
    date_label  = session.get('preferred_date', '—')
    time_label  = session.get('preferred_time', '—')
    _SESSIONS.pop(session_id, None)

    booking = {
        'booking_code': booking_code,
        'doctor_name': doctor['Doctor_Name'],
        'specialty': session.get('specialty'),
        'day_label': day_label,
        'date_label': date_label,
        'time_label': time_label,
        'phone': phone,
    }
    return (
        f"تم تسجيل طلب حجزك بنجاح.\n\n"
        f"رقم الطلب: #{booking_code}\n"
        f"الطبيب: {doctor['Doctor_Name']}\n"
        f"التخصص: {session.get('specialty')}\n"
        f"اليوم: {day_label} ({date_label})\n"
        f"الوقت: {time_label}\n"
        f"الجوال: {phone}\n\n"
        "سيتواصل معك فريق الاستقبال لتأكيد الموعد.\n"
        "للاستفسار: 920000000"
    ), True, booking


def bookable_specialties() -> list[str]:
    """The same specialty list `start()` builds below, factored out so
    `detect_bare_specialty_request()`'s pre-Tier-2 check in pipeline.py
    doesn't need its own separate copy of this query."""
    return [
        r['Specialization'] for r in get_db().execute(
            "SELECT DISTINCT Specialization FROM doctor "
            "WHERE Specialization != 'طوارئ وحوادث' AND Is_Active = 1 ORDER BY Specialization"
        ).fetchall()
    ]


def start(
    session_id: str,
    patient_id: int | None = None,
    preferred_specialty: str | None = None,
    trigger_text: str | None = None,
) -> str:
    specialties = bookable_specialties()

    # trigger_text is the raw message that started this flow (e.g. "ابغى
    # احجز عند دكتور قلب اليوم") — opportunistically pull a specialty out
    # of it so it isn't silently discarded just because it arrived bundled
    # with the booking request instead of as its own later answer. Only
    # tried when triage_flow.py didn't already hand one off explicitly
    # (preferred_specialty set) — that handoff is a confirmed recommendation,
    # this is a best-effort guess from free text.
    from_trigger = False
    if not preferred_specialty and trigger_text:
        preferred_specialty = _detect_specialty_mention(trigger_text, specialties)
        from_trigger = preferred_specialty is not None

    # preferred_specialty set (either way above) skips straight to the
    # doctor list for that specialty instead of asking again. Falls through
    # to the normal full-list flow if the specialty has no active doctors
    # (rare, but shouldn't dead-end the patient).
    if preferred_specialty and preferred_specialty in specialties:
        doctors = [
            dict(r) for r in get_db().execute(
                "SELECT Doctor_ID, Doctor_Name, Available_Days, Available_Hours "
                "FROM doctor WHERE Specialization = ? AND Is_Active = 1", (preferred_specialty,)
            ).fetchall()
        ]
        if doctors:
            next_session = {
                'state': 'await_doctor', 'specialty': preferred_specialty, 'doctors': doctors,
                'patient_id': patient_id,
            }

            # Found live (2026-10-19): the booking TRIGGER message itself can
            # already bundle a specialty, a specific doctor, and a day/time
            # all together ("ابغى احجز عند دكتور سلطان القرني باطنية يوم
            # الاحد الساعة ١٠") — only the specialty was ever pulled out of
            # it here, discarding the rest and still asking "اختر الطبيب"
            # for a doctor the patient already named. Reuses the exact same
            # opportunistic doctor+day+time extraction await_specialty/
            # await_doctor below already apply to their own turns — this is
            # the same gap one step earlier still, closed with one more
            # shared call instead of a third copy of that logic. Guarded
            # against a bare index the same way await_specialty is, though
            # trigger_text realistically is never a bare digit.
            # Found live (2026-10-20): a specialty with exactly one active
            # doctor still made the patient pick that one doctor from a
            # literal one-item list — there's no real choice to make. Any
            # trigger-text doctor match below is therefore moot when there's
            # only one candidate anyway; auto-select it unconditionally and
            # let _advance_past_doctor_choice() opportunistically pull a
            # day/time out of the same trigger message, same as if the
            # patient HAD named this doctor explicitly.
            doctor = (
                doctors[0] if len(doctors) == 1 else
                _match_doctor(trigger_text, doctors)
                if trigger_text and not _looks_like_bare_index(trigger_text) else None
            )
            if doctor:
                resp, _, _ = _advance_past_doctor_choice(session_id, next_session, doctor, trigger_text or '')
                return resp

            # Found live (2026-10-20, multi-slot audit, Tier 3): same gap
            # one step earlier still -- a booking TRIGGER message naming a
            # multi-doctor specialty plus a day/time but no specific
            # doctor ("ابغى احجز عند دكتور باطنية يوم الاثنين الساعة 11")
            # used to drop the day/time the instant the patient is asked
            # to pick a doctor. Stashed the same way await_specialty's own
            # no-doctor branch does, retried by await_doctor below.
            if trigger_text:
                probe_date, probe_day = _parse_day(trigger_text)
                day_given = not (probe_date is None and probe_day == trigger_text.strip())
                if day_given or _looks_like_time(trigger_text):
                    next_session['pending_trigger_text'] = trigger_text
            _SESSIONS[session_id] = next_session
            header = (
                f"تم تحديد تخصص {preferred_specialty} من رسالتك.\nالأطباء المتاحون:\n"
                if from_trigger else
                f"بناءً على الأعراض، ننصح بتخصص {preferred_specialty}.\nالأطباء المتاحون:\n"
            )
            lines = [header]
            for i, d in enumerate(doctors, 1):
                lines.append(f"  {i}. {d['Doctor_Name']}\n     الأيام: {d['Available_Days']} | {d['Available_Hours']}")
            lines.append("\nاختر الطبيب برقمه أو اسمه.")
            return "\n".join(lines)

    # patient_id (set only for an authenticated chat session — see
    # PLAN_2026-09-22.md item 6) rides along in the flow's own persisted
    # state so _save_booking() can record it later; every step below that
    # replaces the whole dict instead of spreading **session must carry it
    # forward explicitly.
    _SESSIONS[session_id] = {'state': 'await_specialty', 'specialties': specialties, 'patient_id': patient_id}
    sp_list = "\n".join(f"  {i}. {s}" for i, s in enumerate(specialties, 1))
    return f"يسعدنا مساعدتك في حجز موعد.\nالتخصصات المتاحة:\n{sp_list}\n\nما التخصص الذي تحتاجه؟"


def step(session_id: str, user_input: str) -> tuple[str, bool, dict | None]:
    """Returns (response, is_done, booking). booking is the structured
    confirmation data (None except on a successful save) — a dedicated
    field so the UI can render a summary card without regex-parsing the
    Arabic confirmation text, which would break the moment its wording
    changes. Clears session when done or on fatal error."""
    if _is_genuine_cancel(user_input):
        _SESSIONS.pop(session_id, None)
        return "تم إلغاء عملية الحجز. لا تتردد بالعودة في أي وقت.", True, None

    session = _SESSIONS.get(session_id, {})
    state = session.get('state')

    # Found live (2026-10-20, dialogue-flow research pass): "رجوع" steps
    # back exactly one slot instead of cancelling the whole booking --
    # _go_back_one_step() returns None at await_specialty (no earlier
    # step), in which case this falls through to the normal per-state
    # handling below, where "رجوع" simply won't match anything and
    # re-prompts the same as any other unrecognized reply would.
    if _is_back(user_input):
        back_result = _go_back_one_step(session_id, session, state)
        if back_result is not None:
            return back_result

    # Found live 2026-10-21 (manual Chrome testing by the project owner):
    # a perfectly natural aside once a doctor is already chosen -- "من هي
    # دكتوره نورة الحارثي" (who is Dr. Noura Al-Harithi) -- got silently
    # swallowed by whichever state happened to be active (await_day read
    # it as a failed day answer and returned "لم أفهم اليوم"). Checked
    # only for the three states that already have a doctor selected
    # (await_day/await_time/await_phone); await_specialty/await_doctor
    # have no doctor yet for this to answer anything about.
    if state in _DOCTOR_QUESTION_STATES:
        doctor_answer = _maybe_answer_doctor_question(session, state, user_input)
        if doctor_answer:
            return doctor_answer, False, None

    # Found live 2026-10-21 (manual Chrome exploratory testing): rejecting
    # the current specialty and naming a different one used to fall
    # straight into whichever "I didn't understand X" message the active
    # state happened to own -- first found at await_day ("لم أفهم اليوم"),
    # then confirmed as the SAME gap at await_doctor/await_time/await_phone
    # too ("لم أتعرف على الطبيب"/"لم أفهم الوقت"/the phone-format error) --
    # the per-state inline fix tried first only covered await_day, so this
    # is now one shared, top-level check covering every state that already
    # has a specialty chosen, instead of four separate copies to keep in
    # sync. Checked before any per-state dispatch so none of them get a
    # chance to misread the switch as a failed answer to their own question.
    if state in _SPECIALTY_SWITCH_STATES:
        switch_result = _maybe_switch_specialty(session_id, session, user_input)
        if switch_result is not None:
            return switch_result

    # ── 1. Pick specialty ────────────────────────────────────────────────────
    if state == 'await_specialty':
        # Found live (2026-10-20, multi-slot audit): _redirect_remainder()
        # was only ever wired into await_day below -- this state still
        # matched against the raw, un-narrowed message, so "لا اريد قلب
        # ابغى عظام" (reject cardiology, want orthopedics) silently matched
        # "قلب" -- the REJECTED specialty, since _match_specialty() just
        # scans for the first specialty it recognizes with no concept of
        # reject-vs-redirect. Confirmed live: booked the rejected specialty
        # with no visible sign anything went wrong. Same fix, same helper,
        # as await_day's own "لا أريد الاثنين، ابغى يوم الثلاثاء" case --
        # see _redirect_remainder()'s own docstring.
        parse_source = _redirect_remainder(user_input) or user_input
        matched = _match_specialty(parse_source, session['specialties'])
        if not matched:
            sp_list = "\n".join(f"  {i}. {s}" for i, s in enumerate(session['specialties'], 1))
            return f"لم أتعرف على التخصص. اختر رقماً أو اسماً من القائمة:\n{sp_list}", False, None

        doctors = [
            dict(r) for r in get_db().execute(
                "SELECT Doctor_ID, Doctor_Name, Available_Days, Available_Hours "
                "FROM doctor WHERE Specialization = ? AND Is_Active = 1", (matched,)
            ).fetchall()
        ]
        if not doctors:
            _SESSIONS.pop(session_id, None)
            return f"عذراً، لا يوجد أطباء متاحون في {matched} حالياً. اتصل على 920000000.", True, None

        next_session = {
            'state': 'await_doctor', 'specialty': matched, 'doctors': doctors,
            'patient_id': session.get('patient_id'),
        }

        # Found live (2026-10-19): a message naming BOTH the specialty AND a
        # specific doctor by name in one turn ("دكتور سلطان القرني باطنية" —
        # plausible since doctor names are public via the /doctors directory
        # and doctor_info replies) had the doctor silently discarded, same
        # bug class as the day/time cases below — the bot would list every
        # doctor in the matched specialty and ask "اختر الطبيب" again, as if
        # the patient hadn't already named exactly which one they wanted.
        # Guarded against a bare index answer ("3") — that digit already
        # means "specialty #3" via _match_specialty above, and _match_doctor
        # would otherwise reinterpret the exact same digit as "doctor #3" in
        # the new list, silently skipping the doctor step on a selection the
        # patient never made.
        #
        # Found live (2026-10-20): a specialty resolving to exactly one
        # active doctor still asked the patient to pick that one doctor from
        # a literal one-item list — there's no real choice to make, so it's
        # auto-selected unconditionally (same reasoning, and same shortcut,
        # as the trigger-text specialty-detection branch in start() above).
        doctor = (
            doctors[0] if len(doctors) == 1 else
            _match_doctor(user_input, doctors) if not _looks_like_bare_index(user_input) else None
        )
        if doctor:
            return _advance_past_doctor_choice(session_id, next_session, doctor, user_input)

        # Found live (2026-10-20, multi-slot audit, Tier 3): a day/time
        # bundled into THIS message ("باطنية يوم الاثنين الساعة 11
        # صباحاً", a multi-doctor specialty with no doctor named) used to
        # be silently dropped the moment the patient is asked to pick a
        # doctor -- there's no doctor yet to validate a day against, so it
        # can't be resolved right now, but it doesn't need to be lost
        # either. Stashed here, retried by await_doctor below once a
        # doctor is actually known.
        probe_date, probe_day = _parse_day(parse_source)
        day_given = not (probe_date is None and probe_day == parse_source.strip())
        if day_given or _looks_like_time(parse_source):
            next_session['pending_trigger_text'] = parse_source
        _SESSIONS[session_id] = next_session
        lines = [f"الأطباء المتاحون في {matched}:\n"]
        for i, d in enumerate(doctors, 1):
            lines.append(f"  {i}. {d['Doctor_Name']}\n     الأيام: {d['Available_Days']} | {d['Available_Hours']}")
        lines.append("\nاختر الطبيب برقمه أو اسمه.")
        return "\n".join(lines), False, None

    # ── 2. Pick doctor ───────────────────────────────────────────────────────
    if state == 'await_doctor':
        doctors = session['doctors']
        # A single-doctor specialty is now auto-selected before this state
        # is ever entered (see start()/await_specialty above) — this is a
        # defensive fallback for any other path that could still land here
        # with just one candidate. There's no real choice to reject: any
        # reply (even one naming no doctor at all, e.g. "ابي الساعة ١١ يوم
        # الاحد") implicitly means this one, so it's never misread as "لم
        # أتعرف على الطبيب" the way a genuine multi-doctor mismatch still is.
        # Found live (2026-10-20, multi-slot audit): same redirect-remainder
        # gap as await_specialty above -- "لا اريد احمد ابغى سلطان" (reject
        # Dr. Ahmed, want Dr. Sultan) silently selected Dr. Ahmed, the
        # REJECTED doctor, since _match_doctor() just returns whichever
        # name it hits first with no reject-vs-redirect awareness.
        # Confirmed live, same severity (a real wrong booking, not just a
        # re-ask). Only applies in the real-matching branch -- a
        # single-doctor specialty's auto-select has nothing to redirect.
        doctor = doctors[0] if len(doctors) == 1 else _match_doctor(_redirect_remainder(user_input) or user_input, doctors)
        if not doctor:
            return "لم أتعرف على الطبيب. حدد الرقم أو الاسم من القائمة.", False, None

        # Found live (2026-10-19): a message naming the doctor AND day AND
        # time together in one turn ("دكتور سلطان يوم الاحد الساعة ١٠") only
        # ever had the doctor extracted here — the day/time bundled into the
        # exact same sentence were silently discarded, and the bot asked "ما
        # اليوم المفضل لديك؟" as if the patient hadn't just answered it,
        # forcing a retype. await_day below already does this same
        # opportunistic extraction one step later (day+time bundled
        # together); _advance_past_doctor_choice() mirrors it one step
        # earlier for doctor+day(+time), and is shared with await_specialty
        # just above for the one-step-further-bundled specialty+doctor case.
        #
        # Found live (2026-10-20, multi-slot audit, Tier 3): a day/time
        # bundled into the EARLIER specialty-resolution turn ("باطنية يوم
        # الاثنين الساعة 11 صباحاً", no doctor named that turn) was stashed
        # as pending_trigger_text above/in start() -- tried here only as a
        # FALLBACK when the CURRENT message (a doctor name/index) has no
        # day of its own, since what the patient is answering right now
        # always takes priority over an earlier turn's bundled info.
        trigger_text = user_input
        pending = session.get('pending_trigger_text')
        if pending:
            probe_date, probe_day = _parse_day(user_input)
            current_has_day = not (probe_date is None and probe_day == user_input.strip())
            if not current_has_day:
                trigger_text = pending
        return _advance_past_doctor_choice(session_id, session, doctor, trigger_text)

    # ── 3. Pick day ──────────────────────────────────────────────────────────
    if state == 'await_day':
        # _redirect_remainder() returns None for an ordinary message (no
        # cancel-word+redirect pattern), in which case parse_source is just
        # user_input unchanged -- see its own docstring for why this is
        # needed at all ("لا أريد الاثنين، ابغى يوم الثلاثاء" parsing to
        # the REJECTED day instead of the wanted one). A specialty-switch
        # message ("لا ابغى اطفال ابغى قلب") never reaches this far --
        # _maybe_switch_specialty() at the top of step() already handled it
        # before any per-state dispatch, including this one.
        parse_source = _redirect_remainder(user_input) or user_input
        preferred_date, preferred_day = _parse_day(parse_source)
        if preferred_date is None and preferred_day == parse_source.strip():
            return "لم أفهم اليوم. اكتب اسم اليوم (مثال: الأحد) أو 'غداً' أو 'اليوم'.", False, None
        doctor = session['doctor']
        if not _has_day(doctor['Available_Days'], preferred_day, preferred_date):
            return (
                f"عذراً، {doctor['Doctor_Name']} غير متاح يوم {preferred_day}. "
                f"الأيام المتاحة: {doctor['Available_Days']}. اختر يوماً آخر."
            ), False, None

        # Found live (2026-10-16, Chrome typing test): a user answering "ما
        # اليوم المفضل لديك؟" with day AND time together ("الاثنين الساعة 4
        # العصر") had the time silently discarded — the day was accepted but
        # await_time still asked again from scratch, ignoring what they'd
        # already typed. If this same message also contains a time that
        # parses, is in-range, and is actually open, use it now and skip
        # straight to the phone step. Any failure here (unparseable, out of
        # range, slot taken) falls through to the normal separate time
        # prompt below instead of rejecting the day the user already
        # successfully gave — purely a bonus for the success case, never a
        # new way to block a booking. Uses parse_source too, same reasoning
        # as the day parse above — a rejected day's own time (if any) must
        # never be mistaken for the wanted one either.
        if _looks_like_time(parse_source):
            candidate_time = _extract_time_phrase(parse_source)
            if (
                candidate_time
                and not _clock_out_of_bounds(candidate_time)
                and _time_in_range(candidate_time, doctor['Available_Hours'])
                and _check_slot_available(doctor['Doctor_ID'], preferred_date, candidate_time)
            ):
                next_session = {
                    **session,
                    'preferred_date': preferred_date, 'preferred_day': preferred_day,
                    'preferred_time': candidate_time,
                }
                # Found live (2026-10-20, multi-slot audit, Tier 3): a
                # phone number bundled alongside the day+time here
                # ("الاثنين الساعة 11 صباحاً ورقم جوالي 0501234567") was
                # never looked at, unlike await_time one step further,
                # which already does this exact check -- the patient had
                # to retype a phone number they already gave.
                candidate_phone = _extract_bundled_phone(parse_source)
                if candidate_phone:
                    return _finalize_booking(session_id, next_session, candidate_phone)
                _SESSIONS[session_id] = {**next_session, 'state': 'await_phone'}
                return (
                    f"تم تحديد {preferred_day} الساعة {candidate_time}.\n"
                    "ممتاز! ما رقم جوالك؟"
                ), False, None

        _SESSIONS[session_id] = {
            **session,
            'state': 'await_time',
            'preferred_date': preferred_date,
            'preferred_day': preferred_day,
        }
        return "جيد! ما الوقت المناسب لك؟", False, None

    # ── 4. Pick time → availability check ───────────────────────────────────
    if state == 'await_time':
        # Found live (2026-10-20, multi-slot audit): the redirect-remainder
        # gap one state further than await_specialty/await_doctor above --
        # "لا أريد الساعة 11 صباحاً، ابغى الساعة 2 ظهراً" (reject 11am,
        # want 2pm) silently matched the FIRST time-shaped substring in the
        # message, which in this phrasing is always the rejected time.
        # Confirmed live all the way to a real completed booking row at the
        # rejected time -- the single highest-severity finding of the
        # audit. Using the redirect remainder here also means the
        # bundled-phone scan below only ever looks at the correct (wanted)
        # half of the message, not the rejected half's own digits.
        raw_input = (_redirect_remainder(user_input) or user_input).strip()
        if not _looks_like_time(raw_input):
            return "لم أفهم الوقت. اكتب وقتاً مثل '10 صباحاً' أو '2 العصر'.", False, None

        # Found live (2026-10-19): this used to validate AND STORE the
        # entire raw message as preferred_time, unlike await_day/
        # await_doctor/await_specialty's own bundled-time extraction one
        # step earlier, which already narrows via _extract_time_phrase()
        # for exactly this reason (that function's own docstring: a bare
        # 'م' anywhere in trailing text -- e.g. the 'م' inside "رقم" --
        # silently forces a PM reading even with no real AM/PM word given).
        # A message like "الساعة 10 ورقم جوالي 0501234567" at THIS step
        # therefore misparsed 10 AM as 22:00, and even when AM/PM was
        # spelled out correctly, the full phone-bearing string still ended
        # up stored and shown back as the booking's "الوقت" field verbatim.
        # Narrows first, same helper the earlier steps already trust; falls
        # back to the raw stripped input only when there's no digit to
        # narrow around (a bare time-of-day word like "العصر" alone,
        # unchanged from before).
        time_match = _TIME_PHRASE_RE.search(raw_input)
        preferred_time = time_match.group(0).strip() if time_match else raw_input

        if _clock_out_of_bounds(preferred_time):
            return "لم أفهم الوقت المدخل. يرجى إدخال وقت صحيح (مثال: 10 صباحاً أو 2:30 م).", False, None
        doctor         = session['doctor']
        preferred_date = session.get('preferred_date')
        preferred_day  = session.get('preferred_day', '')

        if not _time_in_range(preferred_time, doctor['Available_Hours']):
            return (
                f"عذراً، {doctor['Doctor_Name']} يستقبل خلال {doctor['Available_Hours']} فقط. "
                "اختر وقتاً ضمن هذا النطاق."
            ), False, None

        if not _check_slot_available(doctor['Doctor_ID'], preferred_date, preferred_time):
            response = _slot_unavailable_response(doctor, session['specialty'], preferred_day, preferred_date, preferred_time)
            _SESSIONS.pop(session_id, None)
            return response, True, None

        session = {**session, 'preferred_time': preferred_time}

        # Same "use everything already given" principle as the day/doctor
        # steps above, one step further: a phone number bundled into the
        # same message as the time ("الساعة 10 صباحاً ورقم جوالي
        # 0501234567") skips straight to saving the booking instead of
        # asking for the phone number again. Checked against the text with
        # the matched time phrase removed, not the whole message -- the
        # time's own digits must never get swept into the phone-digit scan,
        # since normalize_phone() has no way to tell which digits belong to
        # which field once concatenated.
        remainder = (raw_input[:time_match.start()] + raw_input[time_match.end():]) if time_match else ''
        candidate_phone = normalize_phone(remainder) if remainder.strip() else ''
        if is_valid_saudi_mobile(candidate_phone):
            return _finalize_booking(session_id, session, candidate_phone)

        _SESSIONS[session_id] = {**session, 'state': 'await_phone'}
        return "ممتاز! ما رقم جوالك؟", False, None

    # ── 5. Collect phone → save to DB ────────────────────────────────────────
    if state == 'await_phone':
        phone = normalize_phone(user_input)
        if not is_valid_saudi_mobile(phone):
            return "يرجى إدخال رقم جوال صحيح (مثال: 0501234567).", False, None
        return _finalize_booking(session_id, session, phone)

    _SESSIONS.pop(session_id, None)
    return "حدث خطأ. يرجى البدء من جديد أو الاتصال على 920000000.", True, None
