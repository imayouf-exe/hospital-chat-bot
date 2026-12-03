"""Shared cancel/escape-word matching mechanics, used by every stateful
dialogue flow's own cancel detection.

Extracted 2026-10-20 (dialogue-manager architecture research pass, see
`DIALOGUE_MANAGER_ARCHITECTURE_RESEARCH_2026-10-20.md`). Deliberately NOT a
merged global word list -- `booking_flow.py`'s own `_CANCEL_WORDS`
excludes 'رجوع' (it means "go back one step" there instead), and each of
the other 4 flows keeps its own list as that flow's own data. Also
deliberately NOT a merged notion of "what counts as an exception" --
`booking_flow.py`'s reject-and-redirect check, `triage_flow.py`'s
appointment-vocabulary+state carve-out, and so on are each flow's own
already-correct reasoning, plugged in as `exception_predicate` rather than
hardcoded here. The only thing this module holds is the substring-match-
against-a-word-list mechanics (and the shared zero-width-stripping
`normalize()` dependency) that every flow's own copy had converged on.
"""
from collections.abc import Callable, Iterable

from chatbot.dialogue_text import normalize


def is_cancel(
    text: str,
    words: Iterable[str],
    *,
    normalize_fn: Callable[[str], str] = normalize,
    exception_predicate: Callable[[str, str, str], bool] | None = None,
) -> bool:
    """True if `text` contains any of `words` as a (normalized) substring,
    unless `exception_predicate` says otherwise.

    `normalize_fn` defaults to `dialogue_text.normalize()`'s plain
    behavior, but a caller whose own flow normalizes differently (e.g.
    `booking_flow.py`'s `collapse_whitespace=True`, `consent_flow.py`'s
    `lowercase=True`) should pass its own `_normalize()` wrapper here, so
    this stays byte-for-byte behavior-identical to what each flow's own
    (formerly independent) `_is_cancel()`/`_is_genuine_cancel()` already did.

    `exception_predicate`, if given, is called once per matching word as
    `exception_predicate(raw_text, normalized_text, remainder)`, where
    `remainder` is the normalized text immediately following that match --
    if it returns True for ANY match, this returns False overall (the
    message is read as a correction/redirect/exemption, not a genuine
    cancel). This mirrors `booking_flow.py`'s original `_is_genuine_cancel()`
    loop exactly: a cancel-word match immediately followed by a desire word
    ("لا أريد الاثنين، ابغى يوم الثلاثاء") is a correction, not a
    cancellation; `triage_flow.py`'s own `_is_genuine_cancel()` plugs in its
    appointment-vocabulary+state check the same way.
    """
    text_n = normalize_fn(text)
    matched = False
    for w in words:
        wn = normalize_fn(w)
        idx = text_n.find(wn)
        if idx == -1:
            continue
        matched = True
        if exception_predicate is not None:
            remainder = text_n[idx + len(wn):]
            if exception_predicate(text, text_n, remainder):
                return False
    return matched
