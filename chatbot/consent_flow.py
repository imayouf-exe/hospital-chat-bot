from chatbot.persistent_dict import PersistentDict
from chatbot.dialogue_text import normalize as _dialogue_normalize
from chatbot.cancel_policy import is_cancel as _cancel_policy_is_cancel

_CONSENT_SESSIONS = PersistentDict('consent')

# Found live (2026-10-20, dialogue-flow research pass): booking_flow.py/
# triage_flow.py's own _normalize() strip zero-width characters (ZWSP/
# ZWNJ/ZWJ, LTR/RTL marks, the zero-width no-break space BOM) -- this
# file's independent copy never got that fix ported over, at the one
# gate every conversation must pass through. A zero-width character
# pasted mid-word into a consent reply (easy to pick up from copied
# text, invisible on screen) could silently push an otherwise visually-
# correct "أوافق" below every match in step() below, looping the patient
# on the unclear-reply message with no way to see why. Now handled via
# chatbot.dialogue_text.normalize() (extracted 2026-10-20) -- no local
# _INVISIBLE_CHARS alias kept, since nothing else in this file referenced
# the compiled regex directly.

_CONSENT_MESSAGE = (
    "مرحباً بك في مساعد مستشفى الرعاية.\n\n"
    "قبل أن نبدأ، نحتاج موافقتك على معالجة بياناتك الشخصية والصحية لتقديم "
    "هذه الخدمة، علماً بأن بعض الرسائل قد تتم معالجتها عبر خدمة ذكاء اصطناعي "
    "تابعة لجهة خارجية خارج المملكة لتحسين جودة الإجابات.\n\n"
    "هل توافق على المتابعة؟ اكتب \"أوافق\" للمتابعة، أو \"لا أوافق\" للإنهاء."
)
_DECLINE_MESSAGE = (
    "تم إنهاء المحادثة بناءً على رغبتك. لا يمكننا المتابعة بدون موافقتك على "
    "معالجة بياناتك. يمكنك التواصل مع المستشفى مباشرة إذا احتجت مساعدة."
)
_UNCLEAR_MESSAGE = (
    "لم أفهم ردك. يرجى كتابة \"أوافق\" للمتابعة أو \"لا أوافق\" للإنهاء."
)

_AFFIRMATIVE = ('أوافق', 'موافق', 'موافقة', 'نعم', 'اوافق', 'ok', 'yes')
_NEGATIVE = ('لا أوافق', 'ما أوافق', 'لا اوافق', 'ارفض', 'أرفض', 'no')

# Found live (2026-10-20, dialogue-flow research pass): the universal
# escape word that works at every OTHER flow in this project ("إلغاء")
# did nothing here -- it matched none of _AFFIRMATIVE/_NEGATIVE/
# _HEDGE_MARKERS and fell to the generic "لم أفهم ردك", at the one
# mandatory gate every conversation must pass. Same literal word list
# every other flow's own _CANCEL_WORDS uses (booking_flow.py/
# refill_flow.py/triage_flow.py/disambiguation_flow.py each keep their
# own independent copy, same project-wide pattern). There's no earlier
# step to "go back" to here -- unlike booking_flow.py, where the same
# word now means stepping back one slot -- so every one of these words
# is read as declining, reusing the existing decline path/message
# unchanged rather than inventing new copy.
_CANCEL_WORDS = ('إلغاء', 'الغاء', 'الغي', 'كنسل', 'توقف', 'لا أريد', 'لا ابغى', 'رجوع')

# Found live (2026-10-16, 6-agent QA sweep, agent 5): a bare substring check
# for "أوافق" treated any message merely CONTAINING it as consent given —
# including hedged/deferred replies like "ممكن أوافق بعدين، ما عندي وقت"
# ("maybe I'll agree later, I don't have time"), which is not actually
# consent. This is the sole legal gate for all downstream processing, so an
# affirmative match only counts when the message is short (a direct answer,
# not a hedged aside) and carries none of these deferral/uncertainty markers.
_HEDGE_MARKERS = (
    'ممكن', 'يمكن', 'بعدين', 'لاحقا', 'مو متاكد', 'مش متاكد', 'لست متاكد',
    'اذا', 'لو', 'مو الحين', 'مش الحين', 'ما ادري', 'لا ادري',
)
_MAX_AFFIRMATIVE_TOKENS = 6

# Same desire-word signal booking_flow.py's own redirect detection already
# uses to recognize a genuine new request rather than mere elaboration.
_DESIRE_WORDS = ('أبغى', 'ابغى', 'بغيت', 'ودي', 'اريد', 'أريد', 'حاب', 'أسوي', 'اسوي')


def _normalize(text: str) -> str:
    # `lowercase=True` is this flow's own distinguishing behavior versus
    # the other 4 flows' copies -- see chatbot/dialogue_text.py:normalize()'s
    # own docstring. Only this flow's copy ever did this (its gate would
    # otherwise read "OK"/"ok" as case-sensitive by accident).
    return _dialogue_normalize(text, lowercase=True)


def _leading_affirmative_remainder(text: str) -> str | None:
    """Found live (2026-10-20, multi-slot audit): a bundled affirmative
    reply ("أوافق ابغى احجز دكتور قلب") used to always replay the STALE
    pre-consent pending_message instead of the new request just typed — a
    silent mismatch, worse than an obvious re-ask since it reads as the
    bot ignoring the patient. Detects an affirmative word specifically at
    the START of the message, not merely present anywhere (the broader
    containment check further below in step() already covers that for
    short replies) — a genuine consent answer naturally opens with the
    affirmative word, so this is a safe, position-based signal
    independent of overall message length, unlike _MAX_AFFIRMATIVE_TOKENS.
    Returns the (normalized) text after the matched word, or '' for a
    bare exact match, or None if the message doesn't start with one."""
    normalized = _normalize(text)
    for phrase in _AFFIRMATIVE:
        pn = _normalize(phrase)
        if normalized == pn:
            return ''
        if normalized.startswith(pn) and not normalized[len(pn):len(pn) + 1].isalnum():
            return normalized[len(pn):].strip(' ,،.!؟?؛:\n')
    return None


def _bundled_request(remainder: str) -> str | None:
    """Only treats the remainder after a leading affirmative as a genuine
    new request (replacing the stale pending_message) when it itself
    carries a desire word — otherwise ("أوافق على ذلك"/"أوافق تماماً")
    it's elaboration on the agreement itself, not a new ask, and the
    original pending_message is still what should get replayed (same
    behavior as before this fix — see test_short_affirmative_with_extra_
    words_still_gives_consent)."""
    remainder_n = _normalize(remainder)
    if any(_normalize(w) in remainder_n for w in _DESIRE_WORDS):
        return remainder
    return None


def has_given_consent(session_id: str) -> bool:
    session = _CONSENT_SESSIONS.get(session_id)
    return bool(session and session.get('state') == 'given')


def is_pending(session_id: str) -> bool:
    session = _CONSENT_SESSIONS.get(session_id)
    return bool(session and session.get('state') == 'pending')


def start(session_id: str, first_message: str) -> str:
    _CONSENT_SESSIONS[session_id] = {'state': 'pending', 'pending_message': first_message}
    return _CONSENT_MESSAGE


def step(session_id: str, user_input: str) -> tuple[str | None, str | None]:
    """Returns (terminal_response, replay_message).
    - terminal_response set: send this back as-is (decline, or "please
      clarify" — the prompt stays pending either way for the latter).
    - replay_message set: consent was given: re-run the full pipeline on the
      original first message the user sent before the consent gate, so they
      don't have to repeat themselves.
    """
    session = _CONSENT_SESSIONS.get(session_id) or {}
    normalized = _normalize(user_input)

    if any(_normalize(phrase) in normalized for phrase in _NEGATIVE):
        _CONSENT_SESSIONS.pop(session_id, None)
        return _DECLINE_MESSAGE, None

    # Found live 2026-10-20 (QA sweep, High finding 2): without an
    # exception_predicate, this matched _CANCEL_WORDS ("لا أريد"/"لا ابغى"/
    # etc.) as a bare substring ANYWHERE in the message — so a perfectly
    # natural "أوافق بس لا ابغى اشترك بالنشرة البريدية" ("I agree, I just
    # don't want to subscribe to the newsletter") tripped on the unrelated
    # "لا ابغى" later in the sentence and declined the whole conversation,
    # even though the patient clearly opened with "أوافق". Mirrors
    # booking_flow.py's own exception_predicate pattern: a message that
    # starts with a leading affirmative (same check _leading_affirmative_
    # remainder() below already does) is never read as a genuine decline,
    # regardless of what cancel-shaped vocabulary appears later in it.
    if _cancel_policy_is_cancel(
        user_input, _CANCEL_WORDS, normalize_fn=_normalize,
        exception_predicate=lambda raw, norm, remainder: _leading_affirmative_remainder(raw) is not None,
    ):
        _CONSENT_SESSIONS.pop(session_id, None)
        return _DECLINE_MESSAGE, None

    is_hedged = any(_normalize(marker) in normalized for marker in _HEDGE_MARKERS)

    # Found live (2026-10-20, multi-slot audit): checked first, independent
    # of _MAX_AFFIRMATIVE_TOKENS below — a reply that genuinely opens with
    # "أوافق"/"نعم"/... and bundles a real new request after it must not be
    # blocked just because the whole message runs long, and the bundled
    # request (not the stale pending_message) is what should get replayed.
    if not is_hedged:
        leading_remainder = _leading_affirmative_remainder(user_input)
        if leading_remainder is not None:
            pending = session.get('pending_message', '')
            bundled = _bundled_request(leading_remainder) if leading_remainder else None
            _CONSENT_SESSIONS[session_id] = {'state': 'given'}
            return None, (bundled or pending)

    is_short = len(normalized.split()) <= _MAX_AFFIRMATIVE_TOKENS
    if is_short and not is_hedged and any(
        _normalize(phrase) == normalized or _normalize(phrase) in normalized for phrase in _AFFIRMATIVE
    ):
        pending = session.get('pending_message', '')
        _CONSENT_SESSIONS[session_id] = {'state': 'given'}
        return None, pending

    return _UNCLEAR_MESSAGE, None
