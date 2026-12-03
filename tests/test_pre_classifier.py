from chatbot.pre_classifier import pre_classify, matches_any_pattern_ignoring_length


def test_book_appointment_plain():
    assert pre_classify('أبغى أحجز موعد')[0] == 'book_appointment'


def test_book_appointment_with_connector():
    # regression: \s* used to require zero words between the desire-word and
    # the verb, missing phrasing like "أريد أن أحجز"
    assert pre_classify('أريد أن أحجز موعد')[0] == 'book_appointment'


def test_cancel_appointment_hamza_spelling():
    # regression: only "الغي" (plain alif) was matched at first, missing the
    # more common "ألغي" (hamza) spelling
    assert pre_classify('ألغي موعدي')[0] == 'cancel_appointment'


def test_cancel_appointment_plain_spelling():
    assert pre_classify('الغاء الحجز')[0] == 'cancel_appointment'


def test_check_booking_not_shadowed_by_book_appointment():
    # book_appointment is checked before check_booking in _PATTERNS on purpose
    # (fuzzy match on "حجز" can otherwise catch "حجزي") — this must still route
    # correctly to check_booking
    assert pre_classify('أشوف موعدي')[0] == 'check_booking'


# Found live (2026-10-16, QA sweep): check_booking's own loose 'حجزي'
# alternative (bare possessive noun, no cancel-word required) matched this
# before cancel_appointment got a chance to run, misrouting an explicit
# cancellation request into the lookup flow instead.
def test_cancel_appointment_not_shadowed_by_check_booking_loose_hajzi_match():
    assert pre_classify('ابي الغي حجزي')[0] == 'cancel_appointment'


def test_check_booking_still_wins_without_a_cancel_word():
    assert pre_classify('اشوف حجزي')[0] == 'check_booking'
    assert pre_classify('حجزي وين')[0] == 'check_booking'


def test_greeting():
    assert pre_classify('مرحبا')[0] == 'greeting'


def test_emergency():
    assert pre_classify('إسعاف بسرعة')[0] == 'emergency'


def test_emergency_severe_chest_pain_first_person():
    assert pre_classify('عندي ألم شديد بالصدر')[0] == 'emergency'
    assert pre_classify('أعاني من ألم شديد في الصدر')[0] == 'emergency'
    assert pre_classify('اعاني من وجع قوي بالصدر')[0] == 'emergency'
    assert pre_classify('عندي ألم شديد جداً بالصدر')[0] == 'emergency'


def test_emergency_breathing_difficulty_first_person():
    assert pre_classify('اشعر بضيق تنفس')[0] == 'emergency'
    assert pre_classify('عندي ضيق في التنفس')[0] == 'emergency'
    assert pre_classify('ما اقدر اتنفس')[0] == 'emergency'
    assert pre_classify('لا أقدر أتنفس')[0] == 'emergency'


# Found live (2026-10-20, round-2 pre-classifier sweep): "لا/ما يتنفس"
# only ever matched the masculine third-person conjugation — reporting a
# female third party not breathing ("ابنتي ما تتنفس") silently missed this
# safety-critical gate entirely, while the identical report about a male
# third party correctly matched.
def test_emergency_not_breathing_third_person_both_genders():
    assert pre_classify('ابني ما يتنفس')[0] == 'emergency'
    assert pre_classify('ابنتي ما تتنفس')[0] == 'emergency'
    assert pre_classify('هو لا يتنفس')[0] == 'emergency'
    assert pre_classify('هي لا تتنفس')[0] == 'emergency'
    assert pre_classify('امي لا تتنفس')[0] == 'emergency'
    assert pre_classify('احنا ما نتنفس زين بسبب الدخان')[0] == 'emergency'


# Found live (2026-10-27, adversarial test sweep): نزيف only covered the
# noun form ("bleeding") — a report using the verb form ("زوجتي تنزف
# بشدة") silently missed Tier 0 entirely, with no length-independent
# safety net to catch it when the same phrase is later embedded in a
# longer message (Tier 2's own confidence can collapse on long input).
def test_emergency_bleeding_verb_conjugations():
    assert pre_classify('زوجتي تنزف بشدة')[0] == 'emergency'
    assert pre_classify('ابني ينزف من يده')[0] == 'emergency'
    assert pre_classify('أنا أنزف بشدة')[0] == 'emergency'
    assert pre_classify('انا انزف من راسي')[0] == 'emergency'
    assert pre_classify('عندي نزيف شديد')[0] == 'emergency'


def test_emergency_chest_pain_not_triggered_without_first_person():
    # regression guard: same class of bug as bare طوارئ ("اسم دكتور
    # الطوارئ") — a doctor-lookup or informational question mentioning
    # chest pain/breathing must NOT be flagged as an emergency, only an
    # actual first-person report of it happening.
    assert (pre_classify('أبغى دكتور يعالج ألم شديد بالصدر') or (None,))[0] != 'emergency'
    assert (pre_classify('ما هي أسباب ضيق التنفس؟') or (None,))[0] != 'emergency'
    assert (pre_classify('دكتور ألم الصدر متى متاح') or (None,))[0] != 'emergency'
    assert (pre_classify('كم سعر أشعة الصدر') or (None,))[0] != 'emergency'
    assert pre_classify('اسم دكتور الطوارئ')[0] == 'doctor_info'


def test_medication_refill():
    assert pre_classify('أجدد وصفتي')[0] == 'medication_refill'
    assert pre_classify('إعادة صرف الدواء')[0] == 'medication_refill'


def test_human_escalation():
    assert pre_classify('أريد التحدث مع موظف')[0] == 'human_escalation'
    assert pre_classify('ممثل خدمة العملاء')[0] == 'human_escalation'
    assert pre_classify('حولني لموظف')[0] == 'human_escalation'


def test_human_escalation_not_shadowed_by_doctor_info():
    # "موظف" must not fuzzy-collide with doctor_info's "من الدكتور"-style patterns
    assert pre_classify('من الدكتور المتاح اليوم')[0] == 'doctor_info'


def test_no_match_returns_none():
    assert pre_classify('كم سعر التحليل الشامل تقريباً') is None


# Found live (2026-10-16, 6-agent QA sweep, agent 5): a zero-width char
# embedded mid-word bypassed emergency detection entirely.
def test_emergency_not_bypassed_by_zero_width_space():
    zwsp = '​'
    assert pre_classify(f'لا{zwsp} يتنفس')[0] == 'emergency'
    assert pre_classify(f'إ{zwsp}سعاف')[0] == 'emergency'


def test_emergency_not_bypassed_by_rtl_ltr_marks():
    assert pre_classify('إسعاف‎‏')[0] == 'emergency'


# Found live (2026-10-20, QA sweep, Critical finding 1): has_acute_emergency_
# marker() (reuses this same regex list) didn't recognize heart attack,
# stroke/clot, poisoning, or electric shock at all — a genuine report of any
# of these, phrased with a chronicity/minimizer word, got
# pipeline.py's emergency-minimizer safety net wrongly diluting the 997
# message with "you can also book a regular appointment instead".
def test_emergency_recognizes_heart_attack_stroke_poisoning_electric_shock():
    from chatbot.pre_classifier import has_acute_emergency_marker
    assert has_acute_emergency_marker('جدي عنده نوبة قلبية خفيفة من يومين')
    assert has_acute_emergency_marker('جلطة خفيفة عندي من يومين')
    assert has_acute_emergency_marker('تسممت بسيطة من الاكل امبارح')
    assert has_acute_emergency_marker('انصعق كهربائيا بسيط بس يتحرك زين')
    # Tier-0 fast-path matches these too, same regex list.
    assert pre_classify('عنده نوبة قلبية الحين')[0] == 'emergency'
    assert pre_classify('صار عنده جلطة')[0] == 'emergency'


# Found live 2026-10-21 (manual Chrome exploratory testing): the original,
# unanchored versions of the 4 patterns above (bare "نوبة قلبية"/"جلطة"/
# "تسمم"/"صعق كهربائي" with no possessive/verb anchor at all) were a real
# regression -- these specific terms are commonly asked about
# INFORMATIONALLY, and a bare substring match fired the full 997 emergency
# message for a purely informational question too.
def test_emergency_vocabulary_additions_do_not_fire_on_informational_questions():
    for t in [
        'ودي اعرف اعراض الجلطة', 'ما هي اسباب النوبة القلبية',
        'ما هو التسمم الغذائي', 'ما هي اسباب الصعق الكهربائي',
        'كيف احمي نفسي من الجلطة', 'هل النوبة القلبية خطيرة',
    ]:
        assert pre_classify(t) is None


# Found live (2026-10-20, multi-slot audit): a bundled, multi-slot message
# long enough to miss its own intent's max_tokens cutoff could still score
# high enough against an unrelated FAQ entry to return a canned answer,
# discarding every slot. matches_any_pattern_ignoring_length() is what lets
# pipeline.py skip Tier 1 for exactly this shape of message.
def test_matches_any_pattern_ignoring_length_true_for_a_too_long_match():
    msg = 'كيف أحجز موعد عبر التطبيق مع دكتور قلب يوم الاحد الساعة خمسة ورقم جوالي 0501234567'
    assert pre_classify(msg) is None  # too long for book_appointment's max_tokens=8
    assert matches_any_pattern_ignoring_length(msg) is True


def test_matches_any_pattern_ignoring_length_false_for_no_match_at_all():
    assert matches_any_pattern_ignoring_length('كم سعر التحليل الشامل تقريباً') is False


def test_matches_any_pattern_ignoring_length_true_for_an_ordinary_short_match():
    # Not length-dependent -- an ordinary, already-accepted Tier-0 message
    # also matches when length is ignored (it would have matched anyway).
    assert matches_any_pattern_ignoring_length('أبغى أحجز موعد') is True
