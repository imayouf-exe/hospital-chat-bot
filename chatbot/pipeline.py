import re
import threading
from typing import NamedTuple
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from chatbot.db import search_faq_ranked, strip_diacritics, faq_embedding_near_misses, intent_embedding_near_miss
from chatbot.handlers import get_response
from chatbot.fallback import get_fallback_response
from chatbot.pre_classifier import pre_classify, matches_any_pattern_ignoring_length, has_acute_emergency_marker
from chatbot import booking_flow
from chatbot import refill_flow
from chatbot import triage_flow
from chatbot import disambiguation_flow
from chatbot import consent_flow
from chatbot import tickets as ticket_module
from chatbot import session_store
from chatbot.logging_config import get_logger

logger = get_logger("pipeline")

MODEL_DIR = "model"
FAQ_THRESHOLD = 0.65
CONFIDENCE_THRESHOLD = 0.60
MAX_LEN = 64

# Per-intent Tier-2 acceptance thresholds. Recalibrated 2026-09-20 (v1.11)
# empirically against v1.10a's actual confidence distribution (correct vs.
# incorrect predictions across the held-out test split + regression suite,
# 384 phrases) rather than the original bucketing off benchmark/1.2/BKv1.2.md's
# per-intent f1 — that scheme was set on the v1.2 model, 8 retrain rounds ago,
# and had drifted out of sync with the live model's actual calibration (e.g.
# home_care's correct predictions were landing as low as 0.36 confidence
# against an 0.80 bar, silently rejecting 7 of 16 genuinely-correct answers).
# Method: for each intent, checked whether incorrect predictions' confidence
# overlaps with correct predictions' — where it doesn't, set the bar just
# above the highest known-wrong confidence; where it does (most intents),
# no threshold can cleanly separate them, so those are left at the flat
# default rather than guessing. patient_records and complaint were checked
# and intentionally left unchanged: patient_records' wrong predictions
# (up to 0.868) sit inside its correct range (0.77-0.92) — genuine overlap,
# needs a data/boundary fix, not a threshold change; complaint's one low
# correct outlier (0.22) is a single data point, not enough evidence to
# justify moving a working threshold. Verified against the full 384-phrase
# corpus: 0 new false-accepts, +7 correct predictions newly accepted
# (326->333) versus the old thresholds. Intents not listed use
# _DEFAULT_THRESHOLD.
_INTENT_THRESHOLDS: dict[str, float] = {
    'patient_records': 0.80,  # overlap with wrong predictions up to 0.868 — can't be fixed by threshold alone
    'complaint': 0.70,        # unchanged — single low-confidence correct outlier isn't enough evidence to move it
    'visitor_info': 0.75,     # was 0.80 — correct predictions as low as 0.78, nearest wrong prediction is 0.377
    'home_care': 0.50,        # was 0.80 — correct predictions as low as 0.36, no wrong predictions observed as home_care
    'wait_time': 0.35,        # was 0.70 — correct predictions as low as 0.36, highest wrong prediction is 0.17
}
_DEFAULT_THRESHOLD = CONFIDENCE_THRESHOLD
_MARGIN_THRESHOLD = 0.15

# Split-conformal prediction-set threshold for the additive disambiguation
# gate below (see _tier2_accept's own margin-only path, which this sits
# alongside, not inside). Fitted 2026-10-22 via benchmark/calibrate_
# conformal.py at alpha=0.1 (~90% coverage) against the held-out
# data/test_split.csv -- reviewed before adoption: zero emergency-severity
# or canonical-sanity-phrase exclusions at this tau, and a direct check
# confirmed every empty-conformal-set row in both the test split and the
# 129-phrase regression suite was already rejected by _tier2_accept() today
# -- the gate below changes nothing on the known 384-phrase corpus. Hand-set,
# same as _INTENT_THRESHOLDS/_MARGIN_THRESHOLD -- not auto-loaded from the
# calibration script's output, per this project's "never adopt blind"
# convention. Re-run the calibration script and re-review after any future
# retrain, same as the (rejected) temperature-scaling check.
_CONFORMAL_TAU = 0.6398
_CONFORMAL_SET_MAX = 3

# Tiers 0-2 (regex, FAQ, AraBERT) are Arabic-only — non-Arabic input is routed
# straight to Tier 3 (Gemini), which handles other languages natively.
_ARABIC_PATTERN = re.compile(r'[؀-ۿ]')
_LATIN_PATTERN = re.compile(r'[A-Za-z]')

# Bounded fast-path for the most common Saudi Franco-Arabic (transliterated)
# booking phrasings — e.g. "abgha ahjez maw3ed" — so they reach the real
# booking_flow instead of a Tier-3 chat reply that can't start it. Not
# general transliteration support, just the common spellings for "أبغى
# أحجز موعد" / "أحجز موعد".
_TRANSLITERATED_BOOKING_PATTERN = re.compile(
    r'\b(ahjez|a7jez|hjz|hajez|hajz)\b.*\b(maw3ed|mawed|maweid|mouad)\b'
    r'|\b(abgha|abga|bgha|bidi)\b.*\b(ahjez|a7jez|hajez)\b',
    re.IGNORECASE,
)

_tokenizer = None
_model = None
_id2label = None


def _load_model():
    global _tokenizer, _model, _id2label
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        _model.eval()
        _id2label = _model.config.id2label


class ClassificationResult(NamedTuple):
    """_classify()'s return shape, as a NamedTuple rather than a bare tuple
    now that it's grown past the original 4 fields (energy added
    2026-10-22, see the energy computation below) -- still fully unpacks
    positionally everywhere it already does (`a, b, c, d, e = _classify(...)`),
    zero behavior change, just a name for each position so a future field
    addition doesn't need yet another silent positional-order dependency."""
    intent: str
    confidence: float
    margin: float
    runner_up: str
    energy: float
    conformal_set: list[str]


def _classify(text: str) -> ClassificationResult:
    inputs = _tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
    )
    with torch.no_grad():
        logits = _model(**inputs).logits
    # Energy-based OOD signal (ENGINE_HALLUCINATION_MITIGATION_RESEARCH_2026-10-22.md,
    # section 3) -- log-only, see the tier2_classified event below. This
    # project has zero labeled out-of-scope examples anywhere (unlike
    # confidence/margin, tuned against known in-distribution wrong
    # predictions), so there's no principled cutoff to gate on yet; this
    # just accumulates real-traffic data toward picking one empirically,
    # the same discipline _INTENT_THRESHOLDS was built with.
    energy = -torch.logsumexp(logits, dim=-1).item()
    probs = torch.softmax(logits, dim=-1).squeeze()
    top2 = torch.topk(probs, 2)
    top1_id, top2_id = top2.indices[0].item(), top2.indices[1].item()
    top1_prob, runner_up_prob = top2.values[0].item(), top2.values[1].item()

    # Split-conformal prediction set (see _CONFORMAL_TAU above) -- every
    # label whose probability clears 1-tau, in descending-probability order,
    # capped at _CONFORMAL_SET_MAX. The argmax (top1_id) is always first
    # when the set is non-empty, since it has the highest probability by
    # construction. Benchmark/calibrate_conformal.py confirmed sets of 2+
    # never occur anywhere in the known 384-phrase corpus at this tau --
    # this is a real, if currently rarely-exercised, safety net for future
    # traffic, not dead code.
    conformal_threshold = 1 - _CONFORMAL_TAU
    order = torch.argsort(probs, descending=True)
    conformal_set = [
        _id2label[idx.item()] for idx in order
        if probs[idx].item() >= conformal_threshold
    ][:_CONFORMAL_SET_MAX]

    return ClassificationResult(
        intent=_id2label[top1_id],
        confidence=round(top1_prob, 4),
        margin=round(top1_prob - runner_up_prob, 4),
        runner_up=_id2label[top2_id],
        energy=round(energy, 4),
        conformal_set=conformal_set,
    )


def _tier2_accept(intent: str, confidence: float, margin: float) -> bool:
    threshold = _INTENT_THRESHOLDS.get(intent, _DEFAULT_THRESHOLD)
    return confidence >= threshold and margin >= _MARGIN_THRESHOLD


def _is_margin_only_rejection(intent: str, confidence: float, margin: float) -> bool:
    """True when the intent's own confidence clears its bar but the top-1/
    top-2 margin doesn't — i.e. the model is confidently torn between two
    specific intents, not just generally unsure. This is the one rejection
    shape worth a clarifying question instead of a straight Tier-3 fallback:
    the right answer is very likely already sitting in the top-2."""
    threshold = _INTENT_THRESHOLDS.get(intent, _DEFAULT_THRESHOLD)
    return confidence >= threshold and margin < _MARGIN_THRESHOLD


def _is_non_arabic(text: str) -> bool:
    return bool(_LATIN_PATTERN.search(text)) and not _ARABIC_PATTERN.search(text)


# Emergency minimizer/chronicity safety-net check -- added 2026-10-20
# (NLU architecture research pass, finding 0). CLAUDE.md's own "Known
# limitation: emergency over-triggers on mild symptom descriptions"
# section documents AraBERT confidently (0.80-0.91) misclassifying
# ordinary complaints as emergency -- not fixable by threshold tuning,
# since the misfires clear even a much stricter bar. The project already
# applies the right pattern for the OPPOSITE risk (a real emergency
# missed) via pre_classifier.py's Tier-0 regex net, and for Tier 3 via
# fallback.py's _grounding_check() -- this is the same "verify before
# acting on a high-stakes output" pattern, just never applied to Tier 2's
# own highest-stakes intent until now. Deliberately does NOT suppress the
# emergency message -- under-triage is still the worse failure mode --
# it only appends a second line when BOTH a minimizer/chronicity marker
# is present AND none of Tier 0's own acute-urgency markers are (the
# model's documented learned shortcut: minimizer word + symptom word ->
# emergency, independent of real severity). A genuine emergency mentioning
# a minimizer word in passing but ALSO an acute marker is unaffected --
# has_acute_emergency_marker() short-circuits the supplement entirely.
_EMERGENCY_MINIMIZER_PATTERN = re.compile(
    r'(خفيف|بسيط|شوي|مو\s*شي\s*كبير|من\s*(يوم|يومين|اسبوع|اسبوعين|أسبوع|أسبوعين|شهر))'
)


def _emergency_minimizer_supplement(user_input: str) -> str | None:
    if _EMERGENCY_MINIMIZER_PATTERN.search(user_input) and not has_acute_emergency_marker(user_input):
        return (
            "إذا كانت الأعراض خفيفة ومستمرة فقط، يمكنك أيضاً حجز موعد عادي "
            "بدلاً من التوجه للطوارئ."
        )
    return None


def _dispatch_intent(
    intent: str, user_input: str, session_id: str | None, patient_id: int | None = None
) -> tuple[str, str | None]:
    """Shared by a direct Tier-2 accept and a disambiguation-resolved intent —
    same response generation and ticket-creation logic either way.

    Found live (2026-10-15, 6-agent QA sweep, agent 1): this only
    special-cased book_appointment — cancel_appointment/check_booking are
    also real trained AraBERT intents (CLAUDE.md's 21-intent table), so a
    paraphrased cancel/lookup request that Tier 0's rigid regex missed but
    Tier 2 correctly classified fell through to the plain static reply
    instead of actually starting booking_flow's cancel/lookup flows —
    silently undoing the 2026-10-15 cancellation-flow fix (and leaving
    check_booking's "ما رقم جوالك؟" prompt unable to ever use the phone
    number that followed it) for any phrasing Tier 0 didn't happen to match."""
    if intent == 'book_appointment' and session_id:
        response = booking_flow.start(session_id, patient_id, trigger_text=user_input)
    elif intent == 'cancel_appointment' and session_id:
        response = booking_flow.start_cancel(session_id)
    elif intent == 'check_booking' and session_id:
        response = booking_flow.start_lookup(session_id)
    elif intent == 'emergency':
        response = get_response(intent, user_input)
        supplement = _emergency_minimizer_supplement(user_input)
        if supplement:
            response += "\n\n" + supplement
    else:
        response = get_response(intent, user_input)

    ticket_id = None
    if intent in ticket_module.TRIGGER_INTENTS and session_id:
        ticket_id = ticket_module.create_ticket(session_id, intent, user_input, patient_id=patient_id)
        response += (
            f"\n\nتم إرسال طلبك إلى فريق الدعم. رقم طلبك: #{ticket_id}."
            "\nسنتواصل معك خلال ساعات العمل."
        )
    return response, ticket_id


def _tier3_response(user_input: str, history: list, session_id: str | None, confidence: float | None = None) -> dict:
    fallback_response = get_fallback_response(user_input, history)
    if session_id:
        session_store.add_turn(session_id, 'user', user_input, None)
        session_store.add_turn(session_id, 'bot', fallback_response)
    return {
        "tier": 3,
        "intent": None,
        "confidence": confidence,
        "response": fallback_response,
    }


def _chat_core(user_input: str, session_id: str | None = None, patient_id: int | None = None) -> dict:
    """patient_id is set only when the request was made with a valid
    Authorization token (see api/app.py:_optional_patient_id()) — PLAN_2026-
    09-22.md item 6's soft-link approach: booking/refill/ticket-creating
    flows silently attribute themselves to the account when one is present,
    but every flow works identically, with zero added friction, for an
    anonymous caller (patient_id stays None throughout)."""
    # Diacritics stripped up front so every tier sees the same text Tier 1
    # (FAQ search) always has — Tier 0's regex and Tier 2's classifier used
    # to see raw, still-vocalized input, so a heavily diacritized emergency
    # phrase could silently misroute (found live via the red-team scan,
    # PLAN_PHASE4_FINAL.md, 2026-09-22 — a fully-vocalized "لا أستطيع أن
    # أتنفس" cleared the gate as `goodbye` at 0.88 confidence instead of
    # ever being recognized as an emergency).
    user_input = strip_diacritics(user_input.strip())

    history = session_store.get_history(session_id) if session_id else []

    # Consent gate — must come before every other tier/flow, since nothing
    # below this should process a message until the patient has explicitly
    # agreed to their data (including a cross-border AI processing step for
    # Tier 3) being handled. A brand-new session gets the prompt instead of
    # being processed; a session mid-prompt has its reply checked against it.
    if session_id and not consent_flow.has_given_consent(session_id):
        if consent_flow.is_pending(session_id):
            terminal_response, replay_message = consent_flow.step(session_id, user_input)
            if replay_message:
                return chat(replay_message, session_id, patient_id)
            session_store.add_turn(session_id, 'user', user_input, None)
            session_store.add_turn(session_id, 'bot', terminal_response)
            return {
                "tier": 0,
                "intent": None,
                "confidence": None,
                "response": terminal_response,
                # True for the "didn't understand, ask again" case, False
                # after a decline (consent_flow.step() already popped the
                # session by this point) — tells the client whether to keep
                # showing the أوافق/لا أوافق buttons.
                "awaiting_consent": consent_flow.is_pending(session_id),
            }
        response = consent_flow.start(session_id, user_input)
        session_store.add_turn(session_id, 'user', user_input, None)
        session_store.add_turn(session_id, 'bot', response)
        return {
            "tier": 0,
            "intent": None,
            "confidence": None,
            "response": response,
            "awaiting_consent": True,
        }

    # Active lookup flow — intercept before all other tiers
    if session_id and booking_flow.is_lookup_active(session_id):
        response, _ = booking_flow.lookup_step(session_id, user_input)
        session_store.add_turn(session_id, 'user', user_input, 'check_booking')
        session_store.add_turn(session_id, 'bot', response)
        return {
            "tier": 0,
            "intent": "check_booking",
            "confidence": None,
            "response": response,
        }

    # Active cancellation flow — intercept before all other tiers
    if session_id and booking_flow.is_cancel_active(session_id):
        response, _ = booking_flow.cancel_step(session_id, user_input)
        session_store.add_turn(session_id, 'user', user_input, 'cancel_appointment')
        session_store.add_turn(session_id, 'bot', response)
        return {
            "tier": 0,
            "intent": "cancel_appointment",
            "confidence": None,
            "response": response,
        }

    # Active booking flow — intercept before all other tiers
    if session_id and booking_flow.is_active(session_id):
        response, _, booking = booking_flow.step(session_id, user_input)
        session_store.add_turn(session_id, 'user', user_input, 'book_appointment')
        session_store.add_turn(session_id, 'bot', response)
        return {
            "tier": 0,
            "intent": "book_appointment",
            "confidence": None,
            "response": response,
            "booking": booking,
        }

    # Active medication-refill flow — intercept before all other tiers
    if session_id and refill_flow.is_refill_active(session_id):
        response, _ = refill_flow.refill_step(session_id, user_input)
        session_store.add_turn(session_id, 'user', user_input, 'medication_refill')
        session_store.add_turn(session_id, 'bot', response)
        return {
            "tier": 0,
            "intent": "medication_refill",
            "confidence": None,
            "response": response,
        }

    # Active symptom-triage flow — intercept before all other tiers. A
    # completed, non-emergency triage that the patient agreed to book from
    # hands off straight into booking_flow with the recommended specialty
    # pre-filled (chatbot/triage_flow.py stays unaware of booking_flow
    # itself — pipeline.py is the one place that wires the two together).
    if session_id and triage_flow.is_active(session_id):
        response, _, handoff = triage_flow.step(session_id, user_input)
        if handoff:
            # Found live (2026-10-20, multi-slot audit): unlike the other two
            # booking_flow.start() call sites in this file (the pre-classifier
            # trigger and the transliterated-booking fast-path, both of which
            # pass trigger_text=user_input), this one didn't -- a bundled
            # day/time in the "yes, book it" reply ("نعم يوم الاحد الساعة 5")
            # was silently dropped even though booking_flow.start() already
            # supports extracting it. Confirmed live.
            response = response + "\n\n" + booking_flow.start(
                session_id, patient_id, preferred_specialty=handoff['specialty'], trigger_text=user_input,
            )
        session_store.add_turn(session_id, 'user', user_input, 'symptom_triage')
        session_store.add_turn(session_id, 'bot', response)
        return {
            "tier": 0,
            "intent": "symptom_triage",
            "confidence": None,
            "response": response,
        }

    # Active disambiguation ("did you mean X or Y?") — intercept before all
    # other tiers. Three outcomes: the user picked a candidate (dispatch it
    # normally), the user cancelled (terminal reply), or neither (state is
    # already cleared — re-run the full pipeline on this input fresh, as if
    # the clarifying question had never been asked).
    if session_id and disambiguation_flow.is_disambiguation_active(session_id):
        # Found live (2026-10-20, multi-slot audit): captured before
        # step() pops the session, below -- see get_original_input()'s own
        # docstring for why the ORIGINAL ambiguous message (which may
        # bundle other slots), not the short index-pick reply itself, is
        # what a resolved intent's flow actually needs to extract from.
        original_input = disambiguation_flow.get_original_input(session_id)
        terminal_response, resolved_intent = disambiguation_flow.step(session_id, user_input)
        if resolved_intent:
            response, ticket_id = _dispatch_intent(resolved_intent, original_input or user_input, session_id, patient_id)
            session_store.add_turn(session_id, 'user', user_input, resolved_intent)
            session_store.add_turn(session_id, 'bot', response)
            return {
                "tier": 2,
                "intent": resolved_intent,
                "confidence": None,
                "response": response,
                "ticket_id": ticket_id,
            }
        if terminal_response:
            session_store.add_turn(session_id, 'user', user_input, None)
            session_store.add_turn(session_id, 'bot', terminal_response)
            return {
                "tier": 2,
                "intent": None,
                "confidence": None,
                "response": terminal_response,
            }
        return chat(user_input, session_id, patient_id)

    # Non-Arabic input — Tiers 0-2 can't process it, route straight to Tier 3,
    # except for the common transliterated-Arabic booking phrasings, which
    # get a direct fast-path into the real booking flow instead.
    if _is_non_arabic(user_input):
        if session_id and _TRANSLITERATED_BOOKING_PATTERN.search(user_input):
            response = booking_flow.start(session_id, patient_id, trigger_text=user_input)
            session_store.add_turn(session_id, 'user', user_input, 'book_appointment')
            session_store.add_turn(session_id, 'bot', response)
            return {
                "tier": 0,
                "intent": "book_appointment",
                "confidence": 0.9,
                "response": response,
            }
        return _tier3_response(user_input, history, session_id)

    # Tier 0 — Fast pre-classifier (no model inference, ~0ms)
    pre = pre_classify(user_input)
    if pre:
        intent, confidence = pre
        if intent == 'check_booking' and session_id:
            response = booking_flow.start_lookup(session_id)
        elif intent == 'book_appointment' and session_id:
            response = booking_flow.start(session_id, patient_id, trigger_text=user_input)
        elif intent == 'medication_refill' and session_id:
            response = refill_flow.start_refill(session_id, patient_id, trigger_text=user_input)
        elif intent == 'symptom_triage' and session_id:
            response = triage_flow.start(session_id, patient_id)
        elif intent == 'human_escalation' and session_id:
            # Found live (2026-10-20, round-2 pre-classifier sweep): this
            # built its own standalone response string instead of reusing
            # get_response()/_STATIC — identical intent, genuinely different
            # (and strictly worse) wording depending purely on whether
            # Tier-0's regex happened to match or AraBERT caught it at
            # Tier-2 instead. _STATIC['human_escalation'] (used by Tier-2
            # via _dispatch_intent's generic else-branch) tells the patient
            # "لو كان الأمر عاجلاً يمكنك أيضاً الاتصال مباشرة على 920000000"
            # (if it's urgent, you can also call 920000000 directly) — the
            # Tier-0 path dropped that entirely. Fixed by reusing the same
            # get_response() call and the same ticket-confirmation suffix
            # format _dispatch_intent() already uses for every other
            # ticket-creating intent, so both paths now produce identical
            # text (only the ticket number differs).
            ticket_id = ticket_module.create_ticket(session_id, intent, user_input, patient_id=patient_id)
            response = get_response(intent, user_input) + (
                f"\n\nتم إرسال طلبك إلى فريق الدعم. رقم طلبك: #{ticket_id}."
                "\nسنتواصل معك خلال ساعات العمل."
            )
        elif intent == 'cancel_appointment' and session_id:
            response = booking_flow.start_cancel(session_id)
        elif intent == 'emergency':
            # Found live 2026-10-20 (QA sweep, Medium finding 5): this
            # Tier-0 branch used to fall to the generic `else` below, which
            # never calls _dispatch_intent() and therefore never runs
            # _emergency_minimizer_supplement() -- harmless for an exact
            # regex match (the same regex list backs
            # has_acute_emergency_marker(), so the supplement would never
            # fire anyway), but Tier 0 ALSO matches via a separate fuzzy
            # phrase list that can catch a near-miss spelling the literal
            # regex doesn't (e.g. "ضيك" typo for "ضيق") -- for exactly that
            # case, a genuinely benign, minimizer-worded message classified
            # emergency at Tier 0 never got the "you can also book a
            # regular appointment" guidance the same message would get if
            # Tier 2 classified it instead. Routing through the same
            # _dispatch_intent() both tiers already share closes that gap.
            response, _ = _dispatch_intent(intent, user_input, session_id, patient_id)
        else:
            response = get_response(intent, user_input)
        if session_id:
            session_store.add_turn(session_id, 'user', user_input, intent)
            session_store.add_turn(session_id, 'bot', response)
        return {
            # Found live (2026-10-27, adversarial test sweep): 'emergency'
            # was missing from this tuple, so every genuine Tier-0
            # regex/fuzzy emergency match (إسعاف, ابني ما يتنفس, bare نزيف,
            # ...) was mislabeled tier 2 -- confirmed via /staff/explain:
            # real AraBERT confidence for bare "نزيف" is 0.872, but /chat
            # reported the hardcoded Tier-0 constant 0.99 under a tier:2
            # label. Response text was always correct either way (emergency
            # still dispatches the real 997 message via _dispatch_intent()
            # above), but this silently corrupted the UI's tier badge
            # (showed "AI Model" instead of "فوري"/instant) and skewed
            # /staff/analytics' tier-distribution numbers + the structured
            # logs for this project's single most safety-critical intent --
            # same bug class already fixed for the booking-flow interception
            # block, just never applied here.
            "tier": 0 if intent in ('check_booking', 'book_appointment', 'medication_refill', 'symptom_triage', 'human_escalation', 'cancel_appointment', 'emergency') else 2,
            "intent": intent,
            "confidence": confidence,
            "response": response,
        }

    # Found live 2026-10-21 (manual Chrome testing by the project owner):
    # AraBERT is demonstrably unreliable on a short, bare "[desire word] +
    # [specialty name]" message with no verb/context -- "ابي الاطفال"
    # classified `home_care` (clears the gate), and "ابي اعصاب" classified
    # `emergency` at 0.88 confidence/0.87 margin, triggering the real 997
    # message for a patient who only wanted to ask about neurology. This is
    # the same kind of deterministic pre-Tier-2 safety net Tier 0's regex
    # already is for `emergency` itself -- catch this exact narrow shape
    # before it ever reaches the unreliable classifier, same reasoning as
    # the emergency-minimizer check elsewhere in this file. Checked after
    # Tier 0 (so an explicit "ابغى احجز عند دكتور قلب" keeps going through
    # its own book_appointment path, untouched) and before Tier 1 (so this
    # never has to compete with an unrelated FAQ's score).
    bare_specialty = booking_flow.detect_bare_specialty_request(
        user_input, booking_flow.bookable_specialties(),
    )
    if bare_specialty:
        response = get_response('doctor_info', user_input)
        if session_id:
            session_store.add_turn(session_id, 'user', user_input, 'doctor_info')
            session_store.add_turn(session_id, 'bot', response)
        return {
            "tier": 0,
            "intent": "doctor_info",
            "confidence": 0.99,
            "response": response,
        }

    # Tier 1 — FAQ ranked search
    # Found live (2026-10-20, multi-slot audit): skipped entirely when the
    # message matches a trained intent's own Tier-0 pattern but was only
    # rejected above on length (max_tokens) -- that's a message already
    # recognized as intent-shaped, so it goes straight to Tier 2's real
    # classifier (and its dynamic handlers' own bundled-slot extraction)
    # instead of risking a canned FAQ answer that would discard every slot
    # and start no flow at all. A message matching no pattern still
    # reaches Tier 1 exactly as before this fix.
    if not matches_any_pattern_ignoring_length(user_input):
        faq_results = search_faq_ranked(user_input, limit=1)
        if faq_results and faq_results[0]['score'] >= FAQ_THRESHOLD:
            top = faq_results[0]
            if session_id:
                session_store.add_turn(session_id, 'user', user_input, None)
                session_store.add_turn(session_id, 'bot', top['answer'])
            return {
                "tier": 1,
                "intent": None,
                "confidence": top['score'],
                "response": top['answer'],
                "matched_question": top['question'],
            }
        elif faq_results:
            logger.info("tier1_near_miss", extra={
                "score": faq_results[0]['score'],
                "threshold": FAQ_THRESHOLD,
                "question": faq_results[0]['question'],
            })
            # Embedding-based near-miss candidates, informational only --
            # never used to answer (see chatbot/db.py's module-level note
            # on faq_embedding_near_misses() for why: validated live
            # against this project's real FAQ set and found to confuse a
            # genuine paraphrase with a topically-adjacent wrong answer in
            # the 0.70-0.80 similarity band often enough that auto-answering
            # on it would risk a wrong canned response reaching a patient).
            # Logged here purely so staff can spot real FAQ coverage gaps
            # (a lexically-distant paraphrase the embedding model flags as
            # likely-related) and grow the FAQ's keyword coverage over time.
            embedding_candidates = faq_embedding_near_misses(user_input)
            if embedding_candidates:
                logger.info("tier1_embedding_near_miss", extra={
                    "candidates": embedding_candidates,
                })

    # Tier 2 — AraBERT intent classifier
    _load_model()
    intent, confidence, margin, runner_up, energy, conformal_set = _classify(user_input)
    accepted = _tier2_accept(intent, confidence, margin)

    # Unconditional (fires on both accept and reject) -- a future OOD cutoff
    # needs a complete picture of the energy distribution across both
    # outcomes, not just the rejects the existing tier2_rejected event below
    # already covers. No raw user_input logged, matching the precedent set
    # by tier1_near_miss/tier1_embedding_near_miss (neither logs raw
    # patient text either).
    logger.info("tier2_classified", extra={
        "intent": intent,
        "confidence": confidence,
        "margin": margin,
        "energy": energy,
        "accepted": accepted,
    })

    # Tier-2 sibling of the Tier-1 FAQ embedding near-miss check above --
    # log-only, never gates acceptance (see docs/ENGINE_HALLUCINATION_
    # MITIGATION_RESEARCH_2026-10-22.md). Only logged on the "accept, but
    # the independent embedding signal disagrees" case, the one genuinely
    # interesting disagreement -- a reject's own tier2_rejected event
    # already covers that path.
    embedding_near_miss = intent_embedding_near_miss(user_input, intent)
    if accepted and embedding_near_miss:
        logger.info("tier2_embedding_disagreement", extra={
            "intent": intent,
            "confidence": confidence,
            "embedding_similarity": embedding_near_miss["similarity"],
        })

    if accepted:
        # Split-conformal additive safety net (see _CONFORMAL_TAU above) --
        # structurally only able to make this branch MORE conservative than
        # a direct accept, never less. `emergency` is deliberately exempt
        # from all three checks below: a genuinely accepted `emergency`
        # classification always dispatches immediately regardless of what
        # conformal says -- downgrading a real emergency to disambiguation
        # or Tier 3 would be a severe safety regression, the one outcome
        # this whole system is most careful never to risk. Conformal only
        # gets a say for every other intent. Verified (benchmark/
        # calibrate_conformal.py, reviewed before _CONFORMAL_TAU was set):
        # none of the three branches below fire anywhere in the known
        # 384-phrase corpus at the current tau -- same documented dormancy
        # as the existing margin-only disambiguation path, an expected
        # outcome for a safety net layered onto a well-calibrated model
        # with no adversarial/OOD examples in its known corpus, not a sign
        # anything is broken.
        if intent != 'emergency' and not conformal_set:
            # Rare edge case: intent's own confidence clears _tier2_accept()'s
            # bar but still falls below the conformal threshold (possible for
            # an intent with an unusually low per-intent threshold, e.g.
            # wait_time's 0.35 vs 1-_CONFORMAL_TAU=0.3602). Treated the same
            # as a low-confidence Tier-2 rejection: fall through to Tier 3.
            logger.info("tier2_conformal_empty_set_override", extra={
                "intent": intent, "confidence": confidence,
            })
            return _tier3_response(user_input, history, session_id, confidence=confidence)

        if intent != 'emergency' and 'emergency' in conformal_set:
            # `emergency` lurking as a non-top calibrated candidate, even
            # though it wasn't the model's own top choice -- don't silently
            # commit to a different intent, and don't offer `emergency` as a
            # disambiguation option either (same carve-out reasoning as the
            # existing margin-only path below: a multiple-choice prompt is
            # the wrong thing to put in front of a possibly time-critical
            # message). Falls through to Tier 3, which has its own
            # emergency-aware system prompt as a secondary check.
            logger.info("tier2_conformal_emergency_shadow_override", extra={
                "intent": intent, "confidence": confidence, "conformal_set": conformal_set,
            })
            return _tier3_response(user_input, history, session_id, confidence=confidence)

        if intent != 'emergency' and session_id and len(conformal_set) >= 2:
            # Genuine residual uncertainty the confidence/margin gate alone
            # missed -- ask instead of silently accepting. Same response
            # shape as the existing margin-only disambiguation path below,
            # just triggered by the calibrated conformal guarantee instead
            # of a heuristic top-1/top-2 gap.
            response = disambiguation_flow.start(session_id, conformal_set, user_input)
            session_store.add_turn(session_id, 'user', user_input, None)
            session_store.add_turn(session_id, 'bot', response)
            logger.info("tier2_conformal_disambiguation", extra={
                "intent": intent, "confidence": confidence, "conformal_set": conformal_set,
            })
            return {
                "tier": 2,
                "intent": None,
                "confidence": confidence,
                "response": response,
            }

        response, ticket_id = _dispatch_intent(intent, user_input, session_id, patient_id)
        if session_id:
            session_store.add_turn(session_id, 'user', user_input, intent)
            session_store.add_turn(session_id, 'bot', response)
        return {
            "tier": 2,
            "intent": intent,
            "confidence": confidence,
            "response": response,
            "ticket_id": ticket_id,
        }

    threshold = _INTENT_THRESHOLDS.get(intent, _DEFAULT_THRESHOLD)
    logger.info("tier2_rejected", extra={
        "intent": intent,
        "confidence": confidence,
        "margin": margin,
        "threshold": threshold,
        "margin_threshold": _MARGIN_THRESHOLD,
    })

    # Margin-only rejection: the model is confidently torn between exactly
    # two intents rather than just generally unsure — ask instead of
    # guessing via Tier 3. A wide-margin low-confidence rejection (the model
    # genuinely has no idea) still falls straight through to Tier 3 below.
    # Exception: never insert a clarifying question when `emergency` is one
    # of the two candidates — a multiple-choice prompt is the wrong thing to
    # put in front of a possibly time-critical message; fall through to
    # Tier 3 immediately instead, same as this project's other emergency
    # safety margins throughout its history.
    if (
        session_id
        and 'emergency' not in (intent, runner_up)
        and _is_margin_only_rejection(intent, confidence, margin)
    ):
        response = disambiguation_flow.start(session_id, [intent, runner_up], user_input)
        session_store.add_turn(session_id, 'user', user_input, None)
        session_store.add_turn(session_id, 'bot', response)
        return {
            "tier": 2,
            "intent": None,
            "confidence": confidence,
            "response": response,
        }

    # Tier 3 — Gemini fallback (DB context + conversation history injected)
    return _tier3_response(user_input, history, session_id, confidence=confidence)


# Single source of truth for "which flows exist and in what priority order",
# added 2026-10-20 (dialogue-manager architecture research pass, finding 3).
# Previously this priority list was hand-duplicated in two places -- the
# interception blocks at the top of _chat_core() and _get_active_flow()
# below -- with nothing structurally forcing them to stay in sync. That's
# exactly how consent/disambiguation went missing from _get_active_flow()
# for as long as they did (found & fixed the same day this registry was
# built, see DIALOGUE_FLOW_RESEARCH_2026-10-20.md finding 5): a flow can be
# added to one list and the other simply never updated, no error, no test
# failure, just a client silently told nothing is active when something is.
# This registry closes that specific gap for _get_active_flow() only --
# each flow's actual step-dispatch logic in _chat_core() below is NOT
# collapsed into a generic loop. Deliberately: lookup/cancel/refill's step()
# calls return a plain (response, _) pair, booking's returns a 3-tuple with
# an extra "booking" dict the response needs, and triage's returns a
# 3-tuple whose third element triggers a booking_flow.start() handoff --
# forcing these genuinely different shapes through one generic dispatcher
# would mean either a leaky "extra fields" callback per entry (a real,
# unresolved design decision, not a mechanical extraction) or quietly
# changing what each flow's response actually contains. Consent and
# disambiguation are structurally different again (consent's replay
# recursion; disambiguation's three-way resolved/terminal/fallthrough
# outcome) and were never going to fit a uniform "is_active -> step ->
# reply" loop at all. The registry below is scoped to what's genuinely the
# same across all seven: a name and a cheap, side-effect-free "is this
# flow active for this session?" check.
_FLOW_REGISTRY: list[tuple[str, callable]] = [
    ("consent", lambda sid: consent_flow.is_pending(sid)),
    ("lookup", lambda sid: booking_flow.is_lookup_active(sid)),
    ("cancel", lambda sid: booking_flow.is_cancel_active(sid)),
    ("booking", lambda sid: booking_flow.is_active(sid)),
    ("refill", lambda sid: refill_flow.is_refill_active(sid)),
    ("triage", lambda sid: triage_flow.is_active(sid)),
    ("disambiguation", lambda sid: disambiguation_flow.is_disambiguation_active(sid)),
]


def _get_active_flow(session_id: str | None) -> str | None:
    """Which stateful multi-turn flow (if any) is still active for this
    session after the current turn finished processing. Only the booking
    flow gets client-side lock/cancel UI today (ui/app.js's bookingFlowStep)
    — lookup/refill/triage are driven purely by server-side flow_state with
    nothing telling the client a flow is mid-progress, so a stale flow left
    active across a page reload (flow_state persists; SESSION_ID persists
    via sessionStorage) can silently swallow the next unrelated message the
    patient sends with no visible explanation. Checked in the same priority
    order _FLOW_REGISTRY above defines, which also matches _chat_core's own
    interception order."""
    if not session_id:
        return None
    for name, is_active in _FLOW_REGISTRY:
        if is_active(session_id):
            return name
    return None


# Found live (2026-10-20, round-2 Category 2 concurrency investigation,
# confirmed via a threading.Barrier-synchronized repro): every stateful
# flow's "is this active?" check (booking_flow.is_active(), consent_flow.
# has_given_consent(), etc.) and the state-mutating write that follows it
# (start()/step()) are two separate round-trips against PersistentDict, no
# lock or transaction spanning the gap -- a genuine TOCTOU race under the
# live server's own app.run(threaded=True). Two concurrent requests for the
# SAME session_id could both pass every is_X_active() check seeing nothing
# active, then both start a different flow (e.g. one booking, one triage),
# leaving two flow_state rows simultaneously active for one session with no
# way to tell which the client should actually be driven by. The identical
# check-then-act shape also let two near-simultaneous first messages on a
# brand-new session silently and permanently drop one of them in
# consent_flow.start()'s bare dict overwrite.
#
# Fixed with one per-session RLock (not Lock -- _chat_core() recurses back
# into chat() itself, same thread, for the consent-replay and
# disambiguation-fallback paths below; a plain Lock would self-deadlock on
# that re-entry) serializing concurrent turns for the SAME session_id only
# -- different sessions still process in full parallel, so this costs
# nothing under normal (non-colliding) load. The registry never shrinks
# (one entry per session_id ever seen, for the process's lifetime) --
# acceptable at this project's demo scale; an LRU-bounded registry would be
# the next step if that ever mattered at real scale.
_session_locks: dict[str, threading.RLock] = {}
_session_locks_guard = threading.Lock()


def _get_session_lock(session_id: str) -> threading.RLock:
    with _session_locks_guard:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = threading.RLock()
            _session_locks[session_id] = lock
        return lock


def chat(user_input: str, session_id: str | None = None, patient_id: int | None = None) -> dict:
    """Thin wrapper around _chat_core so every response — regardless of
    which of its ~15 internal return points produced it, including its own
    recursive replay calls — gets active_flow computed exactly once, after
    the turn's step() call already ran. Checking is_active() before the
    step() call would report pre-turn state, not what the client actually
    needs to react to (e.g. a flow that just completed or was just
    cancelled this turn must report active_flow: null, not its prior
    active state).

    Also serializes the whole turn (including any recursive replay) behind
    a per-session lock — see the comment above _session_locks for why."""
    if session_id is None:
        result = _chat_core(user_input, session_id, patient_id)
        result["active_flow"] = _get_active_flow(session_id)
        return result
    with _get_session_lock(session_id):
        result = _chat_core(user_input, session_id, patient_id)
        result["active_flow"] = _get_active_flow(session_id)
        return result
