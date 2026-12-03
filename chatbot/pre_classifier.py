import re
from difflib import SequenceMatcher

# Found live (2026-10-16, 6-agent QA sweep, agent 5): a zero-width space/
# joiner or LTR/RTL mark embedded in an emergency phrase wasn't stripped
# before regex matching, letting it bypass Tier-0's emergency detection
# entirely. Same character class already stripped in booking_flow.py and
# handlers.py's own _normalize() helpers.
_INVISIBLE_CHARS = re.compile('[​‌‍‎‏﻿]')


def _fuzzy_has(text: str, phrase: str, threshold: float = 0.85) -> bool:
    tokens = text.split()
    phrase_tokens = phrase.split()
    n = len(phrase_tokens)
    if n == 0 or len(tokens) < n:
        return False
    target = " ".join(phrase_tokens)
    for i in range(len(tokens) - n + 1):
        window = " ".join(tokens[i:i + n])
        if SequenceMatcher(None, window, target).ratio() >= threshold:
            return True
    return False


_PATTERNS: dict[str, dict] = {
    'emergency': {
        'regex': [
            # Bare "طوارئ" is intentionally excluded — too many false positives
            # (e.g. "اسم دكتور الطوارئ"). Only genuinely urgent patterns below.
            r'إسعاف',
            # Found live (2026-10-20, round-2 pre-classifier sweep): only
            # ever matched the masculine third-person conjugation (يتنفس) —
            # a patient reporting a FEMALE third party not breathing
            # ("ابنتي ما تتنفس", "أمي ما تتنفس") used تتنفس and silently
            # missed this gate entirely, while the identical report about a
            # male third party ("ابني ما يتنفس") correctly matched. The
            # fuzzy list's bare 'لا يتنفس' phrase accidentally caught "لا
            # تتنفس" (one-character SequenceMatcher difference, still above
            # threshold) but never "ما تتنفس" (two differing tokens drops
            # below it) — this was never a deliberate safety net, just
            # incidental fuzzy-match luck that didn't cover every real
            # phrasing. Now matches يتنفس/تتنفس/نتنفس (he/she/we) with
            # either negator (لا/ما) directly in the regex, not relying on
            # fuzzy-match luck for any of them.
            r'لا\s*(يتنفس|تتنفس|نتنفس)', r'ما\s*(يتنفس|تتنفس|نتنفس)',
            # Found live (2026-10-27, adversarial test sweep): نزيف only
            # covers the noun form ("bleeding") -- same gap class as the
            # يتنفس/تتنفس gender fix above, just for bleeding's verb
            # conjugations instead. "زوجتي تنزف بشدة" (my wife is bleeding
            # heavily) used the verb تنزف, which isn't a substring of نزيف,
            # so Tier 0 silently missed it -- correctly classified by Tier 2
            # in isolation (0.91 confidence), but when the identical phrase
            # was embedded in a longer, multi-topic message, Tier 2's own
            # confidence collapsed to 0.277 and fell through to Tier 3 --
            # with no Tier-0 safety net to catch it regardless of length.
            # No negation needed here (unlike breathing) -- bleeding itself,
            # not its absence, is the emergency, so this is a bare match
            # like نزيف already was. Covers the two most natural first/third
            # person conjugations (أنزف also accepted without the hamza, a
            # common informal spelling).
            r'نزيف', r'(تنزف|ينزف|أنزف|انزف)', r'غيبوبة',
            r'سكتة\s*(دماغية|قلبية)?',
            r'حادث\s*مرور',
            r'تشنج', r'فقدان\s*الوعي',
            # Found live 2026-10-20 (QA sweep, Critical finding 1): these are
            # exactly the kind of unambiguous, acute, first-person emergency
            # report نزيف/غيبوبة/تشنج above already cover bare (no context
            # anchor needed, same risk profile this file already accepts for
            # those) -- but were simply absent, so a genuine heart attack/
            # stroke/poisoning/electric-shock report phrased with a
            # chronicity or minimizer word ("نوبة قلبية خفيفة من يومين") got
            # has_acute_emergency_marker()'s "no acute marker" branch wrongly
            # taken, appending "you can book a regular appointment instead"
            # onto what may be a real cardiac/neurological emergency. Note
            # نوبة قلبية (heart attack) is distinct from the already-covered
            # سكتة قلبية (cardiac arrest) -- both are real, separate terms.
            #
            # Found live 2026-10-21 (manual Chrome exploratory testing):
            # the original bare versions of these four ("نوبة قلبية",
            # "جلطة", "تسمم", "صعق كهربائي" with no anchor at all) were a
            # real regression the moment they shipped -- unlike نزيف/
            # غيبوبة/تشنج above, these specific terms are commonly asked
            # about INFORMATIONALLY ("ودي اعرف اعراض الجلطة" -- I want to
            # know stroke symptoms; "ما هي اسباب النوبة القلبية" -- what
            # causes a heart attack), and a bare substring match fired the
            # full 997 message for those too. Re-anchored to the same
            # first-person/active-report style as the chest-pain/breathing
            # patterns below: a possessive marker (عندي/عنده/عندها) must
            # appear adjacent to the term (either order, since Arabic word
            # order puts it before OR after -- "عنده نوبة قلبية" vs "جلطة
            # خفيفة عندي" are both natural), or the term appears as an
            # actual first-person verb conjugation (تسممت/انصعقت), not just
            # the bare noun. All 4 of yesterday's original repro phrases
            # still match (verified); all of today's informational-question
            # phrasings above now correctly do not.
            r'(عندي|عنده|عندها)\s*.{0,15}?نوبة\s*قلبية', r'نوبة\s*قلبية\s*.{0,15}?(عندي|عنده|عندها)',
            r'(عندي|عنده|عندها)\s*.{0,15}?جلطة', r'جلطة\s*.{0,15}?(عندي|عنده|عندها)',
            r'تسممت|تسممنا|(عندي|عنده|عندها)\s*.{0,15}?تسمم',
            r'(صعقت|صعقني|انصعقت|انصعق|انصعقنا).{0,10}كهربائي',
            r'(عندي|عنده|عندها)\s*.{0,15}?صعق\s*كهربائي',
            r'(أبي|أبغى|ابغى|اتصلوا)\s*(إسعاف|مساعدة\s*عاجلة)',
            r'طوارئ.{0,8}(الحين|الان|الآن|فوراً|فورا|عاجل)',
            r'(الحين|الآن|فوراً).{0,8}طوارئ',
            # Severe chest pain / breathing difficulty — anchored to a
            # first-person marker (عندي/أعاني/أشعر), not a bare symptom
            # mention, for the same reason bare طوارئ is excluded above:
            # "أبغى دكتور يعالج ألم شديد بالصدر" (looking for a doctor) and
            # "ما هي أسباب ضيق التنفس؟" (informational) must NOT trigger —
            # only an actual first-person report of it happening now.
            r'(عندي|أعاني\s*من|اعاني\s*من|أشعر\s*ب|اشعر\s*ب)\s*(ألم|وجع|الم)\s*(شديد|قوي|ما\s*يطاق)\s*(جداً|جدا)?\s*(بال|في\s*ال)?صدر',
            r'(عندي|أعاني\s*من|اعاني\s*من|أشعر\s*ب|اشعر\s*ب)\s*(ضيق|صعوبة)\s*(في\s*)?(ال)?تنفس',
            r'(لا|ما)\s*(أقدر|اقدر|أستطيع|استطيع)\s*(أتنفس|اتنفس)',
        ],
        'fuzzy': [
            'إسعاف', 'لا يتنفس', 'غيبوبة',
            'عندي ألم شديد بالصدر', 'عندي ضيق تنفس', 'ما اقدر اتنفس', 'أعاني من ألم شديد بالصدر',
        ],
        'max_tokens': None,
    },
    'greeting': {
        'regex': [
            r'^(أهلا|أهلاً|هلا|مرحبا|مرحباً|السلام عليكم|صباح الخير|مساء الخير|هلو|هاي|ياهلا)\b',
        ],
        'fuzzy': ['أهلا', 'مرحبا', 'السلام عليكم', 'صباح الخير', 'مساء الخير'],
        'max_tokens': 6,
    },
    'goodbye': {
        'regex': [
            r'مع السلامة', r'\bباي\b', r'وداعاً', r'وداعا', r'إلى اللقاء', r'الى اللقاء',
        ],
        'fuzzy': ['مع السلامة', 'وداعاً'],
        'max_tokens': 8,
    },
    'book_appointment': {
        'regex': [
            # "في" allowed alongside "أن/إن" as the optional connector — MSA
            # "أرغب في حجز موعد" uses "في", not "أن", between the desire-verb
            # and the booking noun.
            r'(أريد|اريد|أبغى|ابغى|بغيت|ودي|أود|حابب|حابه|أرغب)\s*(أن\s+|إن\s+|في\s+)?(أحجز|احجز|حجز|أسجل|اسجل)',
            r'(أحجز|احجز)\s*(موعد|لي|عند|مع)',
            r'(حجز|تسجيل|حجز)\s*(موعد\s*)?(جديد|طبي)',
            # Dialectal "أسوي حجز" ("I'll do/make a booking") — the desire-verb
            # (ودي/أبي/...) sits before "أسوي", not directly before "حجز", so
            # the first regex above never reaches it.
            r'(أسوي|اسوي)\s*(حجز|موعد)',
            # Found live (2026-10-15, 6-agent QA sweep, agent 1): typing the
            # UI's own quick-reply chip CAPTION verbatim ("حجز موعد", no
            # desire-verb, no "جديد/طبي" suffix) matched none of the regexes
            # above and fell through all the way to Tier 1's FAQ search,
            # which happened to match an unrelated "how do I book via the
            # app" FAQ entry instead of ever starting the real flow.
            # Anchored to the WHOLE message (not a bare substring check) so
            # this can't swallow a longer sentence that merely contains
            # "حجز موعد" — "الغاء حجز موعد", for instance, must still reach
            # cancel_appointment's own patterns further down in this dict.
            r'^حجز\s*موعد[\s.!؟?]*$',
        ],
        'fuzzy': ['أريد حجز موعد', 'أبغى أحجز', 'حجز موعد جديد'],
        'max_tokens': 8,
    },
    # Found live (2026-10-16, QA sweep): cancel_appointment MUST appear
    # before check_booking in this dict, mirroring book_appointment's own
    # "must appear before check_booking" comment above — check_booking's own
    # loose 'حجزي' alternative (no cancel-word required, just the bare
    # possessive noun) matched "ابي الغي حجزي" first when cancel_appointment
    # was checked later, misrouting an explicit cancellation request into
    # the lookup flow instead. cancel_appointment's first regex already
    # matches that exact phrasing correctly once given the chance to run —
    # see tests/test_pre_classifier.py.
    'cancel_appointment': {
        'regex': [
            r'(إلغاء|الغاء|الغي|ألغي|كنسل)\s*(موعد|حجز|الحجز|الموعد)',
            r'(اريد|أريد|أبغى|ابغى)\s*(إلغاء|الغاء|الغي|ألغي)',
        ],
        'fuzzy': ['إلغاء موعد', 'الغاء الحجز', 'كنسل موعدي', 'ألغي موعدي'],
        'max_tokens': 8,
    },
    'check_booking': {
        'regex': [
            r'(اشوف|أشوف|أتحقق|اتحقق|أستعلم|استعلم|اعرف|أعرف).*(حجز|موعد)',
            r'(حجز|موعد).*(اشوف|أشوف|أتحقق|اتحقق|حالت?ه?)',
            r'حجزي|مواعيدي|موعدي\s*(وين|كيف|وش|ايش|إيش)',
            r'وش\s*(صار|صارلي|صاير).*(موعد|حجز)',
            r'رقم\s*(حجز|موعد|الحجز)',
            r'حالة\s*(حجز|موعد|الحجز)',
            r'كشف\s*(حجز|مواعيد)',
        ],
        # 'حجزي' is intentionally NOT in this fuzzy list (unlike the regex
        # above, which already matches it exactly) — as a fuzzy phrase it
        # scores 0.857 against the bare word "حجز" (threshold 0.85), so any
        # booking request using "حجز" as a noun without "أحجز" right next to
        # a desire-verb (e.g. "أرغب في حجز موعد") was getting misclassified
        # into this lookup intent instead of falling through to book_appointment's
        # own fuzzy list below it. The exact phrase "حجزي" is still caught
        # losslessly by the regex above.
        'fuzzy': ['أشوف موعدي', 'تحقق من موعد', 'حالة الحجز', 'استعلام موعد'],
        'max_tokens': 12,
    },
    'medication_refill': {
        'regex': [
            r'(تجديد|اجدد|أجدد)\s*(وصفة|وصفتي|الوصفة)',
            r'(إعادة|اعادة)\s*صرف\s*(دواء|الدواء|دوائي)',
            r'(اريد|أريد|أبغى|ابغى)\s*(اجدد|أجدد|أعيد|اعيد)\s*(وصفتي|صرف)',
        ],
        'fuzzy': ['تجديد وصفة', 'إعادة صرف الدواء', 'أجدد وصفتي'],
        'max_tokens': 8,
    },
    'doctor_info': {
        'regex': [
            # "من الي ف العيون" / "من اللي في الطوارئ"
            r'من\s*(الي|اللي|هو).*(في|ف\b)',
            # "من الدكتور الي موجود ف العيون"
            r'من\s*(ال)?(دكتور|طبيب)',
            # "اسم (ال)دكتور ..."
            r'اسم\s*(ال)?(دكتور|طبيب)',
            # "وين/فين دكتور [specialty]"
            r'(وين|فين|وش\s*موقع).*(دكتور|طبيب)',
            # "دكاترة / أطباء [قسم]"
            r'(دكاتره|دكاترة|الاطباء|الأطباء)',
        ],
        'fuzzy': ['اسم الدكتور', 'من الدكتور', 'دكتور العيون'],
        'max_tokens': 20,
    },
    'working_hours': {
        'regex': [
            r'(ساعات|اوقات|أوقات|دوام)\s*(العمل|القسم|المستشفى|الطوارئ|الصيدليه|العياده)',
            r'(الحين|الان|الآن)\s*(مفتوح|مفتوحه|شغاله|يشتغل)',
            r'امتى\s*(يفتح|يغلق|يقفل|يشتغل)',
            r'(يفتحون|يقفلون|يشتغلون|تفتح|تقفل)\s*(امتى|متى)',
        ],
        'fuzzy': ['ساعات العمل', 'اوقات الدوام', 'المستشفى مفتوح'],
        'max_tokens': 10,
    },
    'lab_results': {
        'regex': [
            r'(نتائج|نتيجه)\s*(تحاليل|فحوصات|الفحص|التحليل)',
            r'(تحاليل|الفحص|التحليل).{0,15}(متى|امتى|تجهز|جاهز|تكتمل)',
            r'(متى|امتى).{0,10}(تجهز|جاهز|تكتمل).*(نتائج|تحاليل)',
        ],
        'fuzzy': ['نتائج التحاليل', 'تحاليلي جاهزة', 'متى تجهز نتائجي'],
        'max_tokens': 10,
    },
    # Opt-in only, not a general symptom-mention interceptor — per
    # PLAN_PHASE3_SCOPING.md's explicit design decision, casually describing
    # a symptom mid-conversation should keep going to the existing Tier-3
    # Gemini path; only a deliberate request starts the structured flow.
    'symptom_triage': {
        'regex': [
            r'فحص\s*(ال)?أعراض',
            r'(أبغى|ابغى|أريد|اريد)\s*أسوي\s*فحص\s*أعراض',
        ],
        'fuzzy': ['فحص الأعراض', 'أبغى أسوي فحص أعراض'],
        'max_tokens': 8,
    },
    'human_escalation': {
        'regex': [
            r'(أريد|اريد|أبغى|ابغى|ودي)\s*(أتكلم|اتكلم|التحدث|أتحدث|اتحدث)\s*(مع)?\s*(موظف|أحد|احد|شخص|إنسان)',
            r'(موظف|ممثل)\s*(خدمة\s*العملاء|بشري|حقيقي)',
            r'(تحويل|حولني|حولوني)\s*ل?\s*موظف',
            r'(أريد|اريد)\s*(شخص|إنسان)\s*(حقيقي|حقيقية)',
        ],
        'fuzzy': ['أتكلم مع موظف', 'أريد التحدث مع موظف', 'ممثل خدمة العملاء', 'أبغى موظف'],
        'max_tokens': 10,
    },
}


def pre_classify(text: str) -> tuple[str, float] | None:
    text = _INVISIBLE_CHARS.sub('', text).strip()
    token_count = len(text.split())

    for intent, cfg in _PATTERNS.items():
        max_t = cfg['max_tokens']
        if max_t is not None and token_count > max_t:
            continue

        for pattern in cfg['regex']:
            if re.search(pattern, text, re.IGNORECASE):
                return intent, 0.99

        for phrase in cfg['fuzzy']:
            if _fuzzy_has(text, phrase):
                return intent, 0.97

    return None


def has_acute_emergency_marker(text: str) -> bool:
    """True when text matches one of emergency's own Tier-0 regex patterns
    (ignoring max_tokens/fuzzy-match -- those aren't needed here), i.e. a
    genuinely acute marker (not breathing, bleeding, chest pain, a traffic
    accident, etc) is present. Added 2026-10-20 (NLU architecture research
    pass, finding 0) as the "no acute marker present" half of
    chatbot/pipeline.py's emergency minimizer/chronicity safety-net check
    -- reuses this file's own emergency regex list as the single source of
    truth for what counts as acute, rather than a second, drifting copy."""
    text = _INVISIBLE_CHARS.sub('', text).strip()
    for pattern in _PATTERNS['emergency']['regex']:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def matches_any_pattern_ignoring_length(text: str) -> bool:
    """Found live (2026-10-20, multi-slot audit): a bundled, multi-slot
    message long enough to miss its own intent's max_tokens cutoff above
    could still score high enough against an unrelated FAQ entry at
    pipeline.py's Tier 1 to return a canned answer — discarding every
    slot and never reaching Tier 2's classifier or a stateful flow at
    all, worse than a mere re-ask since no flow starts and nothing gets
    extracted (verified live: a 10-token booking-shaped sentence scored
    0.876 against an unrelated FAQ entry). Used by pipeline.py to decide
    whether to skip Tier 1's FAQ check for a message that's clearly
    intent-shaped — a pattern DID match, just too long for the Tier-0
    fast path — giving Tier 2 (the real classifier, with dynamic handlers
    that already extract bundled info themselves, e.g.
    handlers.py:_fmt_doctors's day filter) a chance before ever risking a
    static FAQ answer. Deliberately ignores max_tokens only; a message
    matching no pattern at all still reaches Tier 1 exactly as before
    this fix."""
    text = _INVISIBLE_CHARS.sub('', text).strip()
    for cfg in _PATTERNS.values():
        for pattern in cfg['regex']:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        for phrase in cfg['fuzzy']:
            if _fuzzy_has(text, phrase):
                return True
    return False
