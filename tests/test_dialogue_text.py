"""chatbot/dialogue_text.py is the shared extraction of the text-matching
micro-utilities every stateful dialogue flow (booking/triage/refill/consent/
disambiguation) used to keep its own independent copy of -- see
DIALOGUE_MANAGER_ARCHITECTURE_RESEARCH_2026-10-20.md. These tests exercise
the shared module directly, independent of any one flow."""
from chatbot.dialogue_text import normalize, looks_like_bare_index, INDEX_FILLER_WORDS


def test_normalize_strips_zero_width_characters():
    # ZWSP (200b), ZWNJ (200c), ZWJ (200d), LRM (200e), RLM (200f), BOM/ZWNBSP (feff)
    assert normalize('قل​ب') == 'قلب'
    assert normalize('قل‌ب') == 'قلب'
    assert normalize('قل‍ب') == 'قلب'
    assert normalize('قل‎ب') == 'قلب'
    assert normalize('قل‏ب') == 'قلب'
    assert normalize('قل﻿ب') == 'قلب'


def test_normalize_alef_and_taa_marbuta():
    assert normalize('أحمد إبراهيم آدم') == 'احمد ابراهيم ادم'
    assert normalize('مدرسة') == 'مدرسه'
    assert normalize('مستشفى') == 'مستشفي'


def test_normalize_strips_leading_trailing_whitespace():
    assert normalize('  قلب  ') == 'قلب'


def test_normalize_default_does_not_lowercase():
    assert normalize('OK') == 'OK'


def test_normalize_lowercase_param():
    assert normalize('OK', lowercase=True) == 'ok'
    assert normalize('Yes', lowercase=True) == 'yes'


def test_normalize_default_does_not_collapse_whitespace():
    assert normalize('يوم\nالاحد') == 'يوم\nالاحد'


def test_normalize_collapse_whitespace_param():
    assert normalize('يوم\nالاحد', collapse_whitespace=True) == 'يوم الاحد'
    assert normalize('كلمة    أخرى', collapse_whitespace=True) == 'كلمه اخري'


def test_normalize_collapse_whitespace_and_lowercase_combine():
    assert normalize('A  B', lowercase=True, collapse_whitespace=True) == 'a b'


def test_looks_like_bare_index_true_for_deliberate_answers():
    assert looks_like_bare_index('2') is True
    assert looks_like_bare_index('2.') is True
    assert looks_like_bare_index('رقم 2') is True
    assert looks_like_bare_index('اختار رقم 2') is True
    assert looks_like_bare_index('1\nشكراً') is True
    assert looks_like_bare_index('٢') is True  # Eastern-Arabic digit


def test_looks_like_bare_index_false_for_embedded_digit():
    assert looks_like_bare_index('الساعة 2 العصر') is False
    assert looks_like_bare_index('عندي موعد الساعة 1 الظهر') is False


def test_looks_like_bare_index_false_for_no_digit():
    assert looks_like_bare_index('قلبية وصدرية') is False
    assert looks_like_bare_index('') is False


def test_index_filler_words_contains_expected_entries():
    assert 'رقم' in INDEX_FILLER_WORDS
    assert 'اختر' in INDEX_FILLER_WORDS
