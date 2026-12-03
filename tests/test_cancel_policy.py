"""chatbot/cancel_policy.py is the shared cancel/escape-word matching
mechanics every stateful dialogue flow's own cancel detection now delegates
to -- see DIALOGUE_MANAGER_ARCHITECTURE_RESEARCH_2026-10-20.md. Deliberately
NOT a merged word list or merged exception logic: these tests exercise the
shared substring-match mechanics and the exception_predicate plug-in point
directly, independent of any one flow's own word list/exception reasoning."""
from chatbot.cancel_policy import is_cancel
from chatbot.dialogue_text import normalize

_WORDS = ('إلغاء', 'الغاء', 'توقف', 'رجوع', 'لا أريد')


def test_plain_match_no_exception():
    assert is_cancel('أريد إلغاء الحجز', _WORDS) is True


def test_no_match_returns_false():
    assert is_cancel('أريد حجز موعد', _WORDS) is False


def test_match_is_normalized_alef_variant():
    # 'الغاء' (no hamza) vs 'إلغاء' (hamza under alef) in _WORDS -- the
    # shared normalize() collapses alef variants before matching.
    assert is_cancel('ابي الغي الموعد الغاء', _WORDS) is True


def test_zero_width_character_does_not_defeat_match():
    assert is_cancel('إل​غاء الحجز', _WORDS) is True


def test_custom_normalize_fn_used_instead_of_default():
    # A flow that collapses whitespace (booking_flow.py's own _normalize())
    # must have that behavior honored by is_cancel(), not silently bypassed
    # by a hardcoded default normalize.
    def _collapsing_normalize(text):
        return normalize(text, collapse_whitespace=True)

    assert is_cancel('إلغاء\nالحجز', _WORDS, normalize_fn=_collapsing_normalize) is True


def test_exception_predicate_suppresses_a_match():
    # Mirrors booking_flow.py's _is_genuine_cancel(): a cancel word
    # immediately followed by a desire word is read as a correction, not a
    # genuine cancel.
    desire_words = ('ابغى', 'اريد')

    def exception(text, text_n, remainder):
        return any(normalize(d) in remainder for d in desire_words)

    assert is_cancel('لا أريد الاثنين، ابغى يوم الثلاثاء', _WORDS) is True
    assert is_cancel(
        'لا أريد الاثنين، ابغى يوم الثلاثاء', _WORDS, exception_predicate=exception
    ) is False


def test_exception_predicate_not_called_when_no_match():
    calls = []

    def exception(text, text_n, remainder):
        calls.append(1)
        return True

    assert is_cancel('مرحبا كيف حالك', _WORDS, exception_predicate=exception) is False
    assert calls == []


def test_exception_predicate_only_suppresses_when_it_fires():
    # A genuine cancel with no desire word anywhere afterward stays a real
    # cancel -- the exception only flips the result when it actually fires.
    def never_exempt(text, text_n, remainder):
        return False

    assert is_cancel('إلغاء الحجز من فضلك', _WORDS, exception_predicate=never_exempt) is True


def test_word_lists_stay_independent_per_call():
    # Not a merged global list -- booking_flow.py's own list deliberately
    # excludes 'رجوع' (it means "go back" there), while other flows'
    # lists include it. Both must work correctly from the same shared
    # mechanics, driven purely by the `words` argument.
    booking_words = ('إلغاء', 'الغاء', 'كنسل', 'توقف')
    other_flow_words = ('إلغاء', 'الغاء', 'كنسل', 'توقف', 'رجوع')

    assert is_cancel('رجوع', booking_words) is False
    assert is_cancel('رجوع', other_flow_words) is True
