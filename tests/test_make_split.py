import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import make_split
from data.make_split import ResplitContaminationError, check_no_regression_suite_leak


def _write_suite_csv(path, texts_and_intents):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "expected_intent", "severity"])
        for text, intent, severity in texts_and_intents:
            writer.writerow([text, intent, severity])


def test_no_collision_passes_silently(tmp_path):
    suite_csv = tmp_path / "regression_suite.csv"
    _write_suite_csv(
        suite_csv,
        [
            ("عندي نزيف ما يقف", "emergency", "emergency"),
            ("مع السلامة", "goodbye", "routine"),
        ],
    )
    train_rows = [{"text": "أبغى أحجز موعد"}, {"text": "كيف حالك اليوم"}]

    # Should not raise.
    check_no_regression_suite_leak(train_rows, regression_suite_csv=str(suite_csv))


def test_synthetic_collision_is_detected_and_raises(tmp_path):
    suite_csv = tmp_path / "regression_suite.csv"
    _write_suite_csv(
        suite_csv,
        [
            ("عندي نزيف ما يقف", "emergency", "emergency"),
            ("مع السلامة", "goodbye", "routine"),
        ],
    )
    # Deliberately plant one of the pinned regression-suite phrases into the
    # synthetic "train split" to simulate the resplit-rot failure mode
    # documented in benchmark/1.8/BKv1.8.md -- never done against the real
    # data/train_split.csv or benchmark/regression_suite.csv files.
    train_rows = [
        {"text": "أبغى أحجز موعد"},
        {"text": "عندي نزيف ما يقف"},  # collision
    ]

    with pytest.raises(ResplitContaminationError) as exc_info:
        check_no_regression_suite_leak(train_rows, regression_suite_csv=str(suite_csv))

    assert "عندي نزيف ما يقف" in str(exc_info.value)
    assert "1 regression-suite phrase" in str(exc_info.value)


def test_multiple_collisions_all_listed(tmp_path):
    suite_csv = tmp_path / "regression_suite.csv"
    _write_suite_csv(
        suite_csv,
        [
            ("نص أول", "greeting", "routine"),
            ("نص ثاني", "goodbye", "routine"),
            ("نص ثالث", "emergency", "emergency"),
        ],
    )
    train_rows = [
        {"text": "نص أول"},
        {"text": "نص ثاني"},
        {"text": "نص غير متعلق"},
    ]

    with pytest.raises(ResplitContaminationError) as exc_info:
        check_no_regression_suite_leak(train_rows, regression_suite_csv=str(suite_csv))

    msg = str(exc_info.value)
    assert "2 regression-suite phrase" in msg
    assert "نص أول" in msg
    assert "نص ثاني" in msg
    assert "نص ثالث" not in msg


def test_missing_suite_csv_is_not_an_error(tmp_path):
    missing_path = tmp_path / "does_not_exist.csv"
    train_rows = [{"text": "أي نص"}]

    # Should not raise -- no suite file to check against is not itself a failure.
    check_no_regression_suite_leak(train_rows, regression_suite_csv=str(missing_path))


# Found 2026-10-27: a resplit could draw a regression-suite phrase into
# train_split.csv purely by chance -- check_no_regression_suite_leak() only
# ever detected this after the fact (failing loudly, but still leaving a
# resplit to redo by hand). main() now pins every intents.csv row that
# matches a regression-suite phrase straight to the test split *before* the
# stratified split runs, so it can never land in training regardless of
# random_state. Exercises main() end-to-end against synthetic files
# (monkeypatched module paths), never touching the real project data.
def test_main_pins_regression_suite_phrases_to_test_split(tmp_path, monkeypatch):
    src = tmp_path / "intents.csv"
    with open(src, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "intent"])
        # A pinned phrase repeated enough times that, left unpinned, a
        # stratified 15%-test split over this tiny dataset would be very
        # likely to place at least one copy in train_split.csv -- the
        # fix's job is to guarantee that never happens, not just make it
        # unlikely.
        for i in range(12):
            writer.writerow([f"نص طبيعي رقم {i}", "greeting"])
        writer.writerow(["نص محجوز للاختبار", "emergency"])

    suite_csv = tmp_path / "regression_suite.csv"
    # 'routine' severity -- a 'emergency' severity phrase is deliberately
    # NOT pinned under the policy below, covered by its own test.
    _write_suite_csv(suite_csv, [("نص محجوز للاختبار", "emergency", "routine")])

    train_out = tmp_path / "train_split.csv"
    test_out = tmp_path / "test_split.csv"

    monkeypatch.setattr(make_split, "SRC", str(src))
    monkeypatch.setattr(make_split, "TRAIN_OUT", str(train_out))
    monkeypatch.setattr(make_split, "TEST_OUT", str(test_out))
    monkeypatch.setattr(make_split, "REGRESSION_SUITE_CSV", str(suite_csv))

    make_split.main()  # must not raise / sys.exit

    with open(train_out, encoding="utf-8") as f:
        train_texts = {r["text"] for r in csv.DictReader(f)}
    with open(test_out, encoding="utf-8") as f:
        test_texts = {r["text"] for r in csv.DictReader(f)}

    assert "نص محجوز للاختبار" not in train_texts
    assert "نص محجوز للاختبار" in test_texts


# Found 2026-10-28 (benchmark/1.14/BKv1.14.md, Round A): pinning EVERY
# regression-suite phrase out of training, while methodologically correct,
# demonstrably regressed real emergency-detection performance -- confirmed
# both bundled with new training samples and isolated with zero new
# samples (the same two emergency phrases broke both times). Policy
# decision: 'emergency' severity phrases are excluded from pinning (stay
# eligible for training); 'routine'/'escalation' severity phrases are
# still fully pinned, same as before -- this narrows the original fix's
# scope, it doesn't undo it.
def test_load_regression_suite_texts_excludes_requested_severities(tmp_path):
    suite_csv = tmp_path / "regression_suite.csv"
    _write_suite_csv(
        suite_csv,
        [
            ("نص طارئ", "emergency", "emergency"),
            ("نص تصعيد", "human_escalation", "escalation"),
            ("نص عادي", "greeting", "routine"),
        ],
    )

    all_texts = make_split._load_regression_suite_texts(str(suite_csv))
    assert all_texts == {"نص طارئ", "نص تصعيد", "نص عادي"}

    pinned_texts = make_split._load_regression_suite_texts(
        str(suite_csv), exclude_severities={"emergency"}
    )
    assert pinned_texts == {"نص تصعيد", "نص عادي"}


def test_check_no_regression_suite_leak_exclude_severities_does_not_raise(tmp_path):
    suite_csv = tmp_path / "regression_suite.csv"
    _write_suite_csv(suite_csv, [("عندي نزيف ما يقف", "emergency", "emergency")])

    # The emergency-severity phrase landing in train is the expected,
    # accepted outcome under exclude_severities={"emergency"} -- must not raise.
    check_no_regression_suite_leak(
        [{"text": "عندي نزيف ما يقف"}],
        regression_suite_csv=str(suite_csv),
        exclude_severities={"emergency"},
    )


def test_check_no_regression_suite_leak_still_catches_non_excluded_severity(tmp_path):
    suite_csv = tmp_path / "regression_suite.csv"
    _write_suite_csv(
        suite_csv,
        [
            ("عندي نزيف ما يقف", "emergency", "emergency"),
            ("مع السلامة", "goodbye", "routine"),
        ],
    )

    # 'routine' is not in exclude_severities -- still a real leak.
    with pytest.raises(ResplitContaminationError) as exc_info:
        check_no_regression_suite_leak(
            [{"text": "عندي نزيف ما يقف"}, {"text": "مع السلامة"}],
            regression_suite_csv=str(suite_csv),
            exclude_severities={"emergency"},
        )
    assert "مع السلامة" in str(exc_info.value)
    assert "عندي نزيف ما يقف" not in str(exc_info.value)


def test_main_leaves_emergency_severity_phrases_eligible_for_training(tmp_path, monkeypatch):
    src = tmp_path / "intents.csv"
    with open(src, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "intent"])
        # Two emergency-labeled rows (stratify needs >=2 members/class) --
        # one of them matches a regression-suite phrase.
        writer.writerow(["نص طارئ محجوز", "emergency"])
        writer.writerow(["نص طارئ آخر", "emergency"])
        for i in range(12):
            writer.writerow([f"نص طبيعي رقم {i}", "greeting"])

    suite_csv = tmp_path / "regression_suite.csv"
    _write_suite_csv(suite_csv, [("نص طارئ محجوز", "emergency", "emergency")])

    train_out = tmp_path / "train_split.csv"
    test_out = tmp_path / "test_split.csv"

    monkeypatch.setattr(make_split, "SRC", str(src))
    monkeypatch.setattr(make_split, "TRAIN_OUT", str(train_out))
    monkeypatch.setattr(make_split, "TEST_OUT", str(test_out))
    monkeypatch.setattr(make_split, "REGRESSION_SUITE_CSV", str(suite_csv))

    make_split.main()  # must not raise / sys.exit -- emergency phrase is not pinned

    with open(train_out, encoding="utf-8") as f:
        train_texts = {r["text"] for r in csv.DictReader(f)}
    with open(test_out, encoding="utf-8") as f:
        test_texts = {r["text"] for r in csv.DictReader(f)}

    # The emergency-severity phrase went through the normal stratified
    # split like any other row -- it's in exactly one of the two outputs,
    # not force-pinned to test_split.csv.
    assert ("نص طارئ محجوز" in train_texts) != ("نص طارئ محجوز" in test_texts)
