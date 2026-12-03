import csv
import os
import sys

from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE_DIR, "intents.csv")
TRAIN_OUT = os.path.join(BASE_DIR, "train_split.csv")
TEST_OUT = os.path.join(BASE_DIR, "test_split.csv")
REGRESSION_SUITE_CSV = os.path.join(BASE_DIR, "..", "benchmark", "regression_suite.csv")


class ResplitContaminationError(Exception):
    """Raised when a freshly-written train_split.csv exact-matches a phrase
    pinned in benchmark/regression_suite.csv -- see check_no_regression_suite_leak()."""


def check_no_regression_suite_leak(train_rows, regression_suite_csv=REGRESSION_SUITE_CSV, exclude_severities=()):
    """Guard against held-out-set rot via resplit.

    Already self-diagnosed once by hand in benchmark/1.8/BKv1.8.md (line ~79):
    "a few of the suite's pinned historical phrases... originate from
    intents.csv itself, so a resplit can move them into train_split.csv,
    quietly turning a generalization check into a memorization check."

    A regression-suite phrase is supposed to test genuinely unseen wording --
    if data/intents.csv grows and a resplit happens to draw one of those
    phrases into the training set instead of the held-out set, the
    regression suite silently stops testing what it claims to test for that
    phrase. This asserts that never happens, failing loudly instead of
    silently if it does.

    `train_rows` is a list of dicts with a "text" key (the same shape
    make_split.py already builds before writing train_split.csv).

    `exclude_severities` -- rows in regression_suite_csv whose `severity`
    column matches one of these are not checked at all (as if absent from
    the suite). Defaults to empty, i.e. full strictness, unchanged from
    this function's original behavior -- main() is the one caller that
    opts into excluding 'emergency' severity, per the policy decision in
    benchmark/1.14/BKv1.14.md's Round A section (see _load_regression_
    suite_texts' own docstring for the full rationale). Kept as an
    explicit opt-in here rather than changing the default so this
    function's existing strict-by-default contract and tests are
    unaffected for any other caller.
    """
    suite_texts = _load_regression_suite_texts(regression_suite_csv, exclude_severities=exclude_severities)
    train_texts = {r["text"] for r in train_rows}
    collisions = sorted(suite_texts & train_texts)

    if collisions:
        lines = "\n".join(f"  - {t}" for t in collisions)
        raise ResplitContaminationError(
            f"{len(collisions)} regression-suite phrase(s) landed in the freshly-written "
            f"train_split.csv -- this resplit would silently turn a generalization check "
            f"into a memorization check for these phrases:\n{lines}\n\n"
            f"Fix: either exclude these exact rows from data/intents.csv's training "
            f"portion (e.g. pin them to the test split), or rephrase the colliding "
            f"regression_suite.csv entries so they no longer exact-match a training row. "
            f"Do not just delete the collision silently -- it means the regression suite "
            f"and the training data have started overlapping in wording, which is exactly "
            f"the rot benchmark/1.8/BKv1.8.md already flagged once."
        )


def _load_regression_suite_texts(regression_suite_csv=REGRESSION_SUITE_CSV, exclude_severities=()):
    """Returns the set of regression-suite phrase texts, excluding any row
    whose `severity` column is in `exclude_severities` (a row with no/empty
    severity -- e.g. a suite file predating that column -- is never
    excluded). See check_no_regression_suite_leak's docstring for why
    main() passes exclude_severities={'emergency'}."""
    if not os.path.exists(regression_suite_csv):
        return set()
    with open(regression_suite_csv, encoding="utf-8") as f:
        return {
            r["text"] for r in csv.DictReader(f)
            if r.get("severity") not in exclude_severities
        }


def main():
    with open(SRC, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Found 2026-10-27: a resplit can draw a benchmark/regression_suite.csv
    # phrase into train_split.csv purely by chance (confirmed: 19 real
    # collisions in the pre-this-fix split, several of them pinned
    # emergency-severity sanity phrases tracked across many retrain rounds
    # in CLAUDE.md), silently turning that phrase's regression check from a
    # generalization test into a memorization test -- the exact rot
    # benchmark/1.8/BKv1.8.md already flagged once (see
    # check_no_regression_suite_leak()'s own docstring). Rather than relying
    # on the post-hoc check below to merely detect this after the fact,
    # pin every regression-suite phrase present in intents.csv to the test
    # split BEFORE the stratified split runs, so it can never land in
    # training again regardless of random_state or how intents.csv grows.
    # Deliberately does not touch benchmark/regression_suite.csv itself --
    # rephrasing those pinned phrases would break the historical
    # phrase-level tracking this project's benchmark narrative depends on.
    #
    # Found 2026-10-28 (benchmark/1.14/BKv1.14.md, Round A): pinning EVERY
    # phrase, while methodologically correct, demonstrably regressed real
    # emergency-detection performance -- confirmed twice (bundled with new
    # training samples, and isolated with zero new samples). Mechanistic
    # read: at this project's ~80-samples/intent scale, pulling
    # boundary-defining examples out of training weakens the boundaries
    # they defined, and that cost falls hardest on the already-thinnest,
    # highest-stakes category. Explicit policy decision (project owner's
    # call, not auto-resolved): exclude 'emergency' severity phrases from
    # pinning -- they stay eligible for training, accepting that those ~14
    # phrases may keep testing memorization rather than true generalization,
    # in exchange for protecting the single highest-stakes intent this
    # project has prioritized above methodological purity throughout its
    # history ("under-triage is the worse failure mode"). 'routine' and
    # 'escalation' severity phrases (111 of 129) are still fully pinned --
    # this narrows the original fix's scope, it doesn't undo it.
    #
    # Passed explicitly (not relying on the function's own default arg,
    # which binds REGRESSION_SUITE_CSV's value at definition time) so a
    # monkeypatched module path -- as tests/test_make_split.py's main()
    # test does -- is actually honored here.
    suite_texts = _load_regression_suite_texts(REGRESSION_SUITE_CSV, exclude_severities={"emergency"})
    pinned_test_rows = [r for r in rows if r["text"] in suite_texts]
    splittable_rows = [r for r in rows if r["text"] not in suite_texts]

    texts = [r["text"] for r in splittable_rows]
    labels = [r["intent"] for r in splittable_rows]

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.15, stratify=labels, random_state=42
    )

    with open(TRAIN_OUT, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "intent"])
        writer.writerows(zip(train_texts, train_labels))

    with open(TEST_OUT, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "intent"])
        writer.writerows(zip(test_texts, test_labels))
        writer.writerows((r["text"], r["intent"]) for r in pinned_test_rows)

    print(f"train: {len(train_texts)} rows -> {TRAIN_OUT}")
    print(
        f"test:  {len(test_texts) + len(pinned_test_rows)} rows "
        f"({len(pinned_test_rows)} pinned regression-suite phrases) -> {TEST_OUT}"
    )

    try:
        # Same exclude_severities policy as the pinning step above -- an
        # 'emergency' severity phrase landing in train_texts here is the
        # expected, accepted outcome under this policy, not a leak.
        check_no_regression_suite_leak(
            [{"text": t} for t in train_texts],
            regression_suite_csv=REGRESSION_SUITE_CSV,
            exclude_severities={"emergency"},
        )
    except ResplitContaminationError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print("OK: no routine/escalation-severity regression-suite phrase landed in train_split.csv.")


if __name__ == "__main__":
    main()
