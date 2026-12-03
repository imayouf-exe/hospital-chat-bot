import re
from chatbot.db import fresh_read, normalize_phone, is_valid_saudi_mobile
from chatbot import tickets as ticket_module
from chatbot import booking_flow
from chatbot.persistent_dict import PersistentDict
from chatbot.dialogue_text import (
    INVISIBLE_CHARS as _INVISIBLE_CHARS,
    normalize as _dialogue_normalize,
    looks_like_bare_index as _looks_like_bare_index,
    INDEX_FILLER_WORDS as _INDEX_FILLER_WORDS,
)
from chatbot.cancel_policy import is_cancel as _cancel_policy_is_cancel

_REFILL_SESSIONS = PersistentDict('refill')

_CANCEL_WORDS = ('إلغاء', 'الغاء', 'الغي', 'كنسل', 'توقف', 'لا أريد', 'لا ابغى', 'رجوع')

# _INVISIBLE_CHARS imported above from chatbot.dialogue_text (extracted
# 2026-10-20) -- used both by _normalize() below and directly here by
# _extract_bundled_phone(), same dual use booking_flow.py's own copy had.
# Saudi-mobile-shaped substring regex, ported verbatim from booking_flow.py's
# own _PHONE_SUBSTRING_RE/_extract_bundled_phone() -- see
# _extract_bundled_phone()'s own docstring below for why this file needed
# its own copy of the phone-extraction logic rather than sharing it (out of
# scope for this extraction, which only covers _normalize()/cancel-word
# matching/bare-index detection).
_PHONE_SUBSTRING_RE = re.compile(r'[0٠]?[5٥][0-9٠-٩]{8}')


def _extract_bundled_phone(text: str) -> str | None:
    """Found live (2026-10-20, multi-slot audit): this file's await_phone
    step called normalize_phone() on the ENTIRE message, same as
    booking_flow.py's lookup_step()/cancel_step() did before their own
    2026-10-20 fix — normalize_phone() strips all non-digits and
    concatenates every digit run it finds, so "رقم جوالي 0501234567
    ووصفتي القديمة رقم 3" glued the phone to the trailing "3" into an
    11-digit string that fails validation, even though the phone itself was
    typed correctly. CLAUDE.md explicitly notes that fix's scope excluded
    this file ("refill_flow.py ... untouched") — closed now with the
    identical pattern: a Saudi-mobile-shaped substring scan, tried only as
    a FALLBACK after the existing whole-message normalize_phone() already
    failed, so an already-correctly-formatted single number keeps going
    through the real, already-tested pipeline unchanged."""
    text = _INVISIBLE_CHARS.sub('', text)
    for m in _PHONE_SUBSTRING_RE.finditer(text):
        candidate = normalize_phone(m.group(0))
        if is_valid_saudi_mobile(candidate):
            return candidate
    return None

# Vocabulary refill_flow itself never asks about or produces in any of its
# own prompts ("رقم جوالك", "اختر رقم الدواء") — its presence alongside a
# cancel word is a strong, cheap signal the patient means their OTHER,
# already-existing real appointment, not this refill request.
_APPOINTMENT_WORDS = ('موعد', 'حجز')

# Found live (2026-10-20, dialogue-flow research pass): await_medicine_choice
# below used a bare `re.search(r'\d+', user_input)` -- the identical
# digit-anywhere-in-the-message overreach bug booking_flow.py already fixed
# for its own specialty/doctor index matching on 2026-10-16 (and
# triage_flow.py/disambiguation_flow.py both already ported), never ported
# here. A message restating something unrelated with a number in it (e.g.
# "عندي موعد الساعة 1 الظهر") would silently resolve to medicine #1 instead
# of being rejected as unrecognized. _INDEX_FILLER_WORDS/_looks_like_bare_
# index imported above from chatbot.dialogue_text (extracted 2026-10-20) --
# this file's own copy was ported verbatim into that shared module, zero
# behavior change; kept under their original private names here so every
# call site below needs no changes.


def _normalize(text: str) -> str:
    # Found live (2026-10-20, dialogue-flow research pass): _INVISIBLE_CHARS
    # was already defined in this file (used by _extract_bundled_phone()
    # above), but this function -- the one _is_cancel()/_mentions_appointment()
    # actually match against -- never called it, unlike booking_flow.py/
    # triage_flow.py's own _normalize(). A zero-width character pasted
    # mid-word into a cancel reply could still silently defeat the match.
    return _dialogue_normalize(text)


def _is_cancel(text: str) -> bool:
    return _cancel_policy_is_cancel(text, _CANCEL_WORDS, normalize_fn=_normalize)


def _mentions_appointment(text: str) -> bool:
    """Found live (2026-10-20, round-2 typing sweep): refill_step()'s
    cancel check matched ANY of _CANCEL_WORDS as a bare substring with no
    regard for the rest of the message — a patient mid-refill typing
    "الغاء موعد" (meaning "cancel my OTHER, already-existing real
    appointment") had their refill request silently killed instead of
    ever reaching the real booking_flow.start_cancel() flow, the exact
    same bug class as the cross-intent _CANCEL_WORDS collision already
    documented for booking_flow.py/triage_flow.py. Unlike booking_flow's
    own `_is_genuine_cancel()`, refill has no "reject X, want Y instead"
    redirect concept to detect — the signal here is simpler: refill never
    mentions موعد/حجز itself, so its presence means the patient is talking
    about something else entirely. Known limitation, same shape as
    booking_flow's own documented one: a genuine refill cancellation that
    happens to also mention an appointment in passing ("الغاء الطلب، ادور
    موعد لاحقاً" — cancel this, I'll book an appointment later) would be
    misread as the redirect case. Judged an acceptable trade — a patient
    typing "appointment" vocabulary while trying to cancel a MEDICATION
    REFILL is a far rarer phrasing than genuinely meaning their other
    appointment."""
    text_n = _normalize(text)
    return any(_normalize(w) in text_n for w in _APPOINTMENT_WORDS)


def is_refill_active(session_id: str) -> bool:
    return session_id in _REFILL_SESSIONS


def start_refill(session_id: str, patient_id: int | None = None, trigger_text: str | None = None) -> str:
    # patient_id (set only for an authenticated chat session — see
    # PLAN_2026-09-22.md item 6) is carried through to the pharmacy ticket
    # created at the end of this flow; anonymous sessions still work
    # unchanged (NULL here).
    #
    # Found live (2026-10-20, multi-slot audit): unlike booking_flow.start()
    # (fixed 2026-10-15) and triage_flow's booking handoff (fixed the same
    # day as this), this function had no trigger_text parameter at all --
    # the Tier-0 refill trigger message ("أبي أجدد وصفتي رقم جوالي
    # 0501234567") was discarded entirely, even when it bundled a phone
    # number, forcing the patient to retype it immediately. Opportunistic
    # only: any failure (no phone found, no valid phone shape) falls
    # through to the normal phone prompt, never a new way to block the flow.
    if trigger_text:
        phone = normalize_phone(trigger_text)
        if not is_valid_saudi_mobile(phone):
            phone = _extract_bundled_phone(trigger_text) or phone
        if is_valid_saudi_mobile(phone):
            response, _ = _lookup_by_phone(session_id, phone, patient_id)
            return response
    _REFILL_SESSIONS[session_id] = {'state': 'await_phone', 'patient_id': patient_id}
    return "لإعادة صرف دوائك، يرجى إدخال رقم جوالك المسجل لدينا:"


def _lookup_by_phone(session_id: str, phone: str, patient_id: int | None) -> tuple[str, bool]:
    """Shared by start_refill()'s opportunistic bundled-phone fast path and
    refill_step()'s own await_phone step, so there's one copy of the
    patient/prescription lookup instead of two independently-maintained
    ones."""
    conn = fresh_read()
    try:
        patient = conn.execute(
            "SELECT Patient_ID, Patient_Name FROM patient WHERE Phone = ?", (phone,)
        ).fetchone()
        if not patient:
            _REFILL_SESSIONS.pop(session_id, None)
            return f"لم يتم العثور على مريض مسجل بالرقم {phone}. يرجى الاتصال على 920000000.", True

        medicines = conn.execute(
            "SELECT pm.Medicine_ID, pm.Medicine_Name, pm.Dosage "
            "FROM prescription_medicine pm "
            "JOIN prescription p ON pm.Prescription_ID = p.Prescription_ID "
            "JOIN diagnosis d ON p.Diagnosis_ID = d.Diagnosis_ID "
            "WHERE d.Patient_ID = ? ORDER BY pm.Medicine_ID DESC LIMIT 10",
            (patient['Patient_ID'],),
        ).fetchall()
    finally:
        conn.close()

    if not medicines:
        _REFILL_SESSIONS.pop(session_id, None)
        return "لا توجد وصفات طبية مسجلة على هذا الرقم. يرجى مراجعة طبيبك أولاً.", True

    _REFILL_SESSIONS[session_id] = {
        'state': 'await_medicine_choice',
        'phone': phone,
        'patient_name': patient['Patient_Name'],
        'medicines': [dict(m) for m in medicines],
        'patient_id': patient_id,
    }
    lines = ["أدويتك المسجلة:\n"]
    for i, m in enumerate(medicines, 1):
        dose = f" ({m['Dosage']})" if m['Dosage'] else ""
        lines.append(f"  {i}. {m['Medicine_Name']}{dose}")
    lines.append("\nاختر رقم الدواء الذي تريد إعادة صرفه.")
    return "\n".join(lines), False


def refill_step(session_id: str, user_input: str) -> tuple[str, bool]:
    if _is_cancel(user_input):
        _REFILL_SESSIONS.pop(session_id, None)
        if _mentions_appointment(user_input):
            # Redirect into the real appointment-cancellation flow instead
            # of just dropping the refill request silently — same
            # same-turn pop-then-start handoff shape triage_flow.py
            # already uses for its own booking handoff.
            return booking_flow.start_cancel(session_id), False
        return "تم إلغاء طلب إعادة الصرف. لا تتردد بالعودة في أي وقت.", True

    session = _REFILL_SESSIONS.get(session_id, {})
    state = session.get('state')

    # ── 1. Look up patient + prescriptions by phone ──────────────────────────
    if state == 'await_phone':
        phone = normalize_phone(user_input)
        # Found live (2026-10-20, multi-slot audit): normalize_phone() on
        # the ENTIRE message concatenates every digit run it finds -- a
        # phone bundled with a remembered prescription/medicine number
        # ("رقم جوالي 0501234567 ووصفتي القديمة رقم 3") glued both into one
        # garbage digit string that fails validation, even though the phone
        # itself was typed correctly. Same bug class, same fix,
        # booking_flow.py's lookup_step()/cancel_step() already got on
        # 2026-10-20 -- see _extract_bundled_phone()'s own docstring above
        # for why this file needed its own copy.
        if not is_valid_saudi_mobile(phone):
            phone = _extract_bundled_phone(user_input) or phone
        if not is_valid_saudi_mobile(phone):
            return "رقم الجوال غير صحيح. مثال: 0501234567", False

        return _lookup_by_phone(session_id, phone, session.get('patient_id'))

    # ── 2. Pick medicine → create pharmacy ticket ────────────────────────────
    if state == 'await_medicine_choice':
        meds = session['medicines']
        m = re.search(r'\d+', user_input) if _looks_like_bare_index(user_input) else None
        idx = int(m.group()) - 1 if m else -1
        if not (0 <= idx < len(meds)):
            return "يرجى اختيار رقم صحيح من القائمة.", False

        chosen = meds[idx]
        message = f"طلب إعادة صرف: {chosen['Medicine_Name']} — المريض: {session['patient_name']} ({session['phone']})"
        ticket_id = ticket_module.create_ticket(
            session_id, 'medication_refill', message, session['phone'], session.get('patient_id')
        )
        _REFILL_SESSIONS.pop(session_id, None)
        return (
            f"تم إرسال طلب إعادة الصرف لـ {chosen['Medicine_Name']} إلى الصيدلية.\n"
            f"رقم الطلب: #{ticket_id}\nسيتم التواصل معك عند جاهزية الدواء."
        ), True

    _REFILL_SESSIONS.pop(session_id, None)
    return "حدث خطأ. يرجى البدء من جديد أو الاتصال على 920000000.", True
