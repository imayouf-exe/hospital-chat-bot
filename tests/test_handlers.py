import re
from datetime import date, timedelta
from chatbot.handlers import (
    _SPECIALTY_SYNONYMS, _normalize, get_response, _fmt_doctors, _extract_day,
    _ISO_TO_CANONICAL_DAY, _STATIC, _DYNAMIC,
)


# Found live (2026-10-16, QA sweep): dict keys here must already be in
# _normalize()'d form since every lookup normalizes the input first — 'كلى'
# (alef maksura ى) never matched because _normalize() converts ى→ي before
# the lookup runs, silently making that key permanently dead code. "دكتور
# كلى" fell through to the full unfiltered 12-doctor directory instead of
# just the مسالك بولية doctor.
def test_kidney_synonym_key_matches_its_own_normalization():
    assert _normalize('كلى') in _SPECIALTY_SYNONYMS
    assert _SPECIALTY_SYNONYMS[_normalize('كلى')] == 'مسالك بولية'


def test_doctor_info_kidney_query_returns_only_the_matching_specialty():
    resp = get_response('doctor_info', 'دكتور كلى')
    assert 'مسالك بولية' in resp
    # Must be filtered to just that specialty, not the full directory —
    # spot-check that an unrelated specialty's doctor isn't also listed.
    assert 'قلبية وصدرية' not in resp


# Found live (2026-10-16, dialect QA sweep): 'نسا' (dropped hamza, common
# Khaleeji/Gulf colloquial spelling) wasn't a registered synonym key —
# _normalize() doesn't fold away a trailing hamza (ء), so it never matched
# 'نساء'. "...عند دكتور نسا" fell through to the full specialty list
# instead of resolving to نساء وتوليد.
def test_womens_colloquial_no_hamza_synonym_key_registered():
    assert 'نسا' in _SPECIALTY_SYNONYMS
    assert _SPECIALTY_SYNONYMS['نسا'] == 'نساء وتوليد'


# Found live (2026-10-20, typed-phrasing probe): "متى تجهز نتائجي"-style
# questions are answered two different ways depending on which tier
# catches them — faq ids 12/31 give a specific turnaround time, but most
# natural phrasings of this exact question score below the FAQ threshold
# and land on this Tier-2 handler instead, which never mentioned timing at
# all despite that being the actual point of the question. Mirrors the
# FAQ's own established wording so the answer is consistent either way.
def test_lab_results_mentions_turnaround_time():
    resp = get_response('lab_results')
    assert 'مدة انتظار النتائج' in resp
    assert 'ساعات' in resp and 'ساعة' in resp


# Found live (2026-10-20, dynamic-handler typing sweep): "اليوم"/"غداً"
# references were never resolved here at all -- only literal weekday names
# matched _DAY_MAP -- so "دكتور قلب اليوم" silently skipped the day filter
# entirely instead of resolving to the real current weekday. Mirrors the
# fix booking_flow.py's _has_day() already got for the same gap on
# 2026-10-15 -- can't share code across the two files (see _extract_day's
# own _ISO_TO_CANONICAL_DAY comment), so this needs its own regression test.
def test_extract_day_resolves_today_and_tomorrow_to_real_weekday():
    today_label = _ISO_TO_CANONICAL_DAY[date.today().isoweekday()]
    tomorrow_label = _ISO_TO_CANONICAL_DAY[(date.today() + timedelta(days=1)).isoweekday()]
    assert _extract_day('دكتور قلب اليوم') == today_label
    assert _extract_day('دكتور قلب غداً') == tomorrow_label
    assert _extract_day('دكتور قلب بكرة') == tomorrow_label
    assert _extract_day('دكتور قلب باكر') == tomorrow_label


# Found live (same sweep): only the bare definite article 'ال' was stripped
# before a synonym-dict lookup -- the equally common preposition+article
# compound 'بال' ("with/at the") was never stripped, so "دكتور بالقلب"/
# "المختص بالاذن" fell through to the full unfiltered doctor list instead
# of the one specialty actually named.
def test_fmt_doctors_matches_specialty_behind_bal_prefix():
    resp = get_response('doctor_info', 'ودي دكتور بالقلب')
    assert 'قلبية وصدرية' in resp
    assert 'عيون' not in resp


# Found live (2026-10-20, round-2 _STATIC/_DYNAMIC extension sweep): the
# lab_results turnaround-time footer's own "920000000 داخلي 200" was
# invented without checking it against _STATIC['second_opinion'], which
# already claims the identical extension for a completely different
# department -- a real patient calling either number for the wrong
# reason. Guards against this exact bug class recurring: every internal
# "داخلي NNN" extension rendered by this module must be unique.
def test_internal_extensions_are_all_unique():
    seen: dict[str, str] = {}

    def check(intent: str, text: str) -> None:
        for ext in re.findall(r'داخلي\s*(\d+)', text):
            assert ext not in seen or seen[ext] == intent, (
                f"extension {ext} used by both {seen.get(ext)!r} and {intent!r}"
            )
            seen[ext] = intent

    for intent, entry in _STATIC.items():
        for variant in (entry if isinstance(entry, list) else [entry]):
            check(intent, variant)
    # department_info/working_hours pull live, free-text DB rows -- a real
    # department (e.g. the ER's own directory entry) legitimately sharing
    # an extension with a hardcoded _STATIC message isn't a bug, so those
    # two are excluded here; every other _DYNAMIC handler's extension text
    # (currently just lab_results) is hardcoded Python source, same as
    # _STATIC, and belongs in this same uniqueness check.
    for intent, fn in _DYNAMIC.items():
        if intent in ('department_info', 'working_hours'):
            continue
        check(intent, fn())
