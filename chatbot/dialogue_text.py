"""Shared text-matching micro-utilities used by every stateful dialogue flow
(`booking_flow.py`, `triage_flow.py`, `refill_flow.py`, `consent_flow.py`,
`disambiguation_flow.py`). Pure functions only, no classes, no I/O.

Extracted 2026-10-20 (dialogue-manager architecture research pass, see
`DIALOGUE_MANAGER_ARCHITECTURE_RESEARCH_2026-10-20.md`): each of the 5 flow
files above had independently converged on the same zero-width-character
regex, the same alef/ة normalization, and the same bare-index detection --
and fixes to one copy kept failing to get ported to the others (the single
most repeated finding shape across two same-day audits). This is a pure
extraction of already-converged, already-identical logic -- no flow's
observable behavior changes.
"""
import re

# Zero-width/invisible characters (ZWSP, ZWNJ, ZWJ, LRM, RLM, the zero-width
# no-break space / BOM) that can be pasted mid-word (easy to pick up from
# copied text, invisible on screen) and silently survive into a
# SequenceMatcher/substring comparison downstream, pushing an otherwise
# visually-correct typed answer below match threshold. Written as explicit
# \u escapes, not literal invisible glyphs, so the codepoints stay auditable
# in the source itself -- this project's own established convention
# (previously violated in 3 of the 5 flow files, each keeping an
# independent copy of this exact regex pasted as literal invisible glyphs
# instead; confirmed identical codepoints across all 5 before unifying).
INVISIBLE_CHARS = re.compile('[​‌‍‎‏﻿]')

_ALEF_MAP = {'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ة': 'ه', 'ى': 'ي'}


def normalize(text: str, *, lowercase: bool = False, collapse_whitespace: bool = False) -> str:
    """Strips invisible/zero-width characters, applies the alef/ة/ى
    normalization every flow's own copy already did, and strips leading/
    trailing whitespace.

    Two optional params exist because the 5 original copies weren't
    actually identical beyond their differing cancel-word lists -- this
    extraction is deliberately behavior-preserving, not a silent
    unification of real differences:
    - `lowercase`: only `consent_flow.py`'s own copy did this (its gate
      otherwise reads "ok"/"OK" as case-sensitive by accident) -- every
      other flow leaves case untouched.
    - `collapse_whitespace`: only `booking_flow.py`'s own copy collapsed
      internal whitespace runs to a single space (needed so a pasted
      multi-line day/time/doctor answer doesn't carry an embedded newline
      into a `SequenceMatcher`/substring comparison) -- `triage_flow.py`/
      `refill_flow.py`/`consent_flow.py`/`disambiguation_flow.py` never had
      this and don't need it for their own single-choice matching.

    Each flow's own thin `_normalize()` wrapper passes whichever of these
    its original copy actually used, so call sites elsewhere in this
    codebase need no changes.
    """
    text = INVISIBLE_CHARS.sub('', text)
    if collapse_whitespace:
        text = re.sub(r'\s+', ' ', text)
    for src, dst in _ALEF_MAP.items():
        text = text.replace(src, dst)
    text = text.strip()
    if lowercase:
        text = text.lower()
    return text


# Common filler words stripped before `looks_like_bare_index()`'s token
# count check -- identical across booking_flow.py/triage_flow.py/
# refill_flow.py/disambiguation_flow.py (consent_flow.py has no index
# concept at all, it's a yes/no/decline gate).
INDEX_FILLER_WORDS = ('رقم', 'اختار', 'اخترت', 'اختر', 'الرقم', 'شكراً', 'شكرا')


def looks_like_bare_index(text: str) -> bool:
    """True for a deliberate '2'/'رقم 2'/'2.' index answer -- false for a
    digit that merely appears somewhere inside an unrelated longer message
    (e.g. 'الساعة 2 العصر', a time given as a day/time answer, or 'عندي
    موعد الساعة 1 الظهر', a restated unrelated question). Stripping common
    filler words and punctuation first and requiring EXACTLY one token left
    (the digit itself) means a digit embedded in a longer sentence about
    something else entirely no longer qualifies, while '2', '2.', 'رقم 2',
    and '1\\nشكراً' (a pasted multi-line reply with a trailing pleasantry)
    all still do.

    Identical, verbatim logic across all 4 flows that had their own copy --
    extracted with zero behavior change."""
    stripped = re.sub(r'[\s.,:؛!؟?)\(]+', ' ', text).strip()
    tokens = [t for t in stripped.split() if t not in INDEX_FILLER_WORDS]
    return len(tokens) == 1 and bool(re.fullmatch(r'[١-٩1-9]', tokens[0]))
