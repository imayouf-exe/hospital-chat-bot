"""Retrain-safety gate -- the new step 9.5 of CLAUDE.md's "## Retraining" workflow.

Run this manually, locally, AFTER a new model has been copied into `model/`
(workflow step 6) and BEFORE treating it as accepted (i.e. before finishing
step 9 / moving on to the backup-retention cleanup in step 10). It automates
the comparison step 9's own instructions already describe doing by hand
("Compare the pass count and the below-gate list against the previous
version's saved output ... any phrase that flips from passing to failing is
a real regression worth investigating").

WHY THIS CAN'T RUN IN CI: `model/model.safetensors` is `.gitignore`d (540MB,
deliberately kept out of git) and training happens interactively in a Colab
notebook, not from a scripted entrypoint. A GitHub Actions runner has no way
to obtain a candidate checkpoint to test, so this has to be a local script a
human runs after downloading new weights, not a CI job.

WHAT IT DOES
------------
1. Runs `benchmark/eval.py`'s and `benchmark/regression_check.py`'s logic
   (imported directly as `eval.run()` / `regression_check.run()` -- not
   shelled out, and the model is loaded once and shared between both) against
   whatever is currently sitting in `model/`.
2. Finds a baseline ("last known-good result") to compare against:
     a. The most recent row in `benchmark/history.csv` marked `accepted` --
        NOT simply the most recent row. Three of this project's own past
        rounds (the v1.13 attempts) are rejected rows that would be a
        actively wrong baseline to compare a new candidate against, so a
        rejected row is always skipped in favor of the next most recent
        accepted one.
     b. If `history.csv` doesn't exist yet (fresh checkout) or has no
        accepted row at all, falls back to the highest-versioned
        `benchmark/1.X/regression_check_output.txt` on disk, skipping any
        version directory whose own `BKv1.X.md` write-up's first 1000 chars
        contain the word "REJECTED" (this project's own consistent
        convention for marking a rejected round, e.g. `benchmark/1.13/BKv1.13.md`
        opens with "Two Rejected Attempts") -- the same safety reasoning as
        (a), just applied to the on-disk fallback instead of a CSV column.
        Aggregate accuracy/f1 baseline in this fallback path is parsed from
        the sibling `BKv1.X.md`'s own printed "Validation Accuracy"/
        "Validation F1 Macro" lines; if neither source has them, the
        accuracy/f1 check is skipped with a clearly printed warning rather
        than silently treated as passing.
   Per-phrase regression-suite detail (which specific phrases previously
   passed / cleared the gate) always comes from the chosen
   `regression_check_output.txt` -- `history.csv` only stores aggregate
   counts by design (see its own column list), never phrase-level detail.
3. Exits non-zero, printing a clear diff, if ANY of:
     - aggregate accuracy OR f1_macro dropped versus the baseline,
     - any regression-suite phrase that previously PASSED now FAILS,
     - any regression-suite phrase that previously cleared the production
       confidence/margin acceptance gate (`chatbot/pipeline.py`'s
       `_tier2_accept` -- reused via `regression_check.py`'s own `run()`,
       never reimplemented here) now falls below it.
4. Exits 0 with a clear "no regression detected" message otherwise.
5. On a clean (exit-0) run, OPTIONALLY appends a new row to
   `benchmark/history.csv` -- pass `--append-history --version X.Y
   --model-backup-ref REF`. Off by default specifically so a self-comparison
   / smoke-test run never appends a bogus duplicate row for a version that
   didn't actually change. A real future retrain should pass
   `--append-history` once this same gate run has already reported clean.

USAGE
-----
    python3 benchmark/gate.py
    python3 benchmark/gate.py --json benchmark/gate_output.json
    python3 benchmark/gate.py --append-history --version 1.14 \\
        --model-backup-ref model_backup_v1.10a

CAN'T BE LIVE-TESTED AGAINST A REAL NEW RETRAIN TODAY (there isn't one).
Smoke-tested instead by running it against the CURRENT `model/` (the live
v1.10a weights) compared against itself -- via `benchmark/history.csv`'s
backfilled v1.10a row (aggregate baseline) and
`benchmark/1.10a/regression_check_output.txt` (phrase-level baseline). A
correct run reports zero regressions in that configuration, since nothing
about the model actually changed -- this confirms the comparison logic
itself works end-to-end, not just that the script imports cleanly.
"""

import argparse
import csv
import json
import os
import re
import sys

BENCHMARK_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(BENCHMARK_DIR, "..")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, BENCHMARK_DIR)

import eval as eval_mod  # noqa: E402  (benchmark/eval.py)
import regression_check  # noqa: E402  (benchmark/regression_check.py)
from src.predict import load_model  # noqa: E402

HISTORY_CSV = os.path.join(BENCHMARK_DIR, "history.csv")
SUITE_CSV = os.path.join(BENCHMARK_DIR, "regression_suite.csv")

HISTORY_FIELDS = [
    "version",
    "dataset_row_count",
    "split_seed",
    "accuracy",
    "f1_macro",
    "regression_pass_count",
    "regression_below_gate_count",
    "status",
    "model_backup_ref",
    "notes",
]

_FAIL_LINE_RE = re.compile(
    r"^\s*\[(?P<expected>[^\]]+?) -> (?P<predicted>[^\]]+?)\]\s+"
    r"conf=(?P<conf>[\d.]+)\s+margin=(?P<margin>[\d.]+)(?:\s+severity=\S+)?\s+(?P<text>.+)$"
)
_BELOW_GATE_LINE_RE = re.compile(
    r"^\s*\[(?P<expected>[^\]]+?)\]\s+conf=(?P<conf>[\d.]+)\s+margin=(?P<margin>[\d.]+)"
    r"(?:\s+severity=\S+)?\s+(?P<text>.+)$"
)
_SUMMARY_RE = re.compile(r"Regression suite:\s*(\d+)/(\d+) correct")
_BELOW_GATE_COUNT_RE = re.compile(r"Correct but below production acceptance gate:\s*(\d+)")
_VAL_ACC_RE = re.compile(r"Validation Accuracy\s*:\s*([\d.]+)")
_VAL_F1_RE = re.compile(r"Validation F1 Macro\s*:\s*([\d.]+)")


def _all_suite_texts():
    with open(SUITE_CSV, encoding="utf-8") as f:
        return [r["text"] for r in csv.DictReader(f)]


def _version_sort_key(dirname):
    m = re.match(r"(\d+)\.(\d+)(.*)", dirname)
    if not m:
        return (-1, -1, dirname)
    major, minor, suffix = m.groups()
    return (int(major), int(minor), suffix)


def _benchmark_version_dirs():
    dirs = [
        d
        for d in os.listdir(BENCHMARK_DIR)
        if os.path.isdir(os.path.join(BENCHMARK_DIR, d)) and re.match(r"\d+\.\d+", d)
    ]
    return sorted(dirs, key=_version_sort_key, reverse=True)


def _dir_is_rejected(dirpath):
    for fn in os.listdir(dirpath):
        if fn.upper().startswith("BK") and fn.lower().endswith(".md"):
            with open(os.path.join(dirpath, fn), encoding="utf-8") as f:
                head = f.read(1000)
            if "REJECTED" in head.upper():
                return True
    return False


def find_latest_regression_txt():
    """Highest-versioned benchmark/1.X/regression_check_output.txt on disk,
    skipping any version directory whose BKv1.X.md marks it REJECTED."""
    for d in _benchmark_version_dirs():
        dirpath = os.path.join(BENCHMARK_DIR, d)
        txt_path = os.path.join(dirpath, "regression_check_output.txt")
        if os.path.exists(txt_path) and not _dir_is_rejected(dirpath):
            return d, txt_path
    return None, None


def parse_regression_txt(path):
    """Parse a saved regression_check.py text dump into phrase-level data."""
    with open(path, encoding="utf-8") as f:
        content = f.read()

    m = _SUMMARY_RE.search(content)
    pass_count = int(m.group(1)) if m else None
    total = int(m.group(2)) if m else None
    m = _BELOW_GATE_COUNT_RE.search(content)
    below_gate_count = int(m.group(1)) if m else None

    failures = {}
    below_gate = {}
    for line in content.splitlines():
        m = _FAIL_LINE_RE.match(line)
        if m:
            failures[m.group("text")] = {
                "expected": m.group("expected"),
                "predicted": m.group("predicted"),
                "confidence": float(m.group("conf")),
                "margin": float(m.group("margin")),
            }
            continue
        m = _BELOW_GATE_LINE_RE.match(line)
        if m:
            below_gate[m.group("text")] = {
                "expected": m.group("expected"),
                "confidence": float(m.group("conf")),
                "margin": float(m.group("margin")),
            }

    return {
        "pass_count": pass_count,
        "total": total,
        "below_gate_count": below_gate_count,
        "failures": failures,
        "below_gate": below_gate,
    }


def parse_bk_md_for_eval_numbers(version_dir):
    dirpath = os.path.join(BENCHMARK_DIR, version_dir)
    for fn in os.listdir(dirpath):
        if fn.upper().startswith("BK") and fn.lower().endswith(".md"):
            with open(os.path.join(dirpath, fn), encoding="utf-8") as f:
                content = f.read()
            m_acc = _VAL_ACC_RE.search(content)
            m_f1 = _VAL_F1_RE.search(content)
            if m_acc and m_f1:
                return float(m_acc.group(1)), float(m_f1.group(1))
    return None, None


def load_history():
    if not os.path.exists(HISTORY_CSV):
        return []
    with open(HISTORY_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def most_recent_accepted_row(history_rows):
    for row in reversed(history_rows):
        if row.get("status", "").strip().lower() == "accepted":
            return row
    return None


def build_baseline():
    """Returns (baseline dict, list of human-readable notes about where the
    baseline came from / what's missing)."""
    notes = []
    history_rows = load_history()
    accepted_row = most_recent_accepted_row(history_rows)

    baseline = {
        "source": None,
        "version": None,
        "accuracy": None,
        "f1_macro": None,
        "regression_pass_count": None,
        "regression_below_gate_count": None,
        "phrase_failures": {},
        "phrase_below_gate": {},
    }

    if accepted_row is not None:
        baseline["source"] = f"benchmark/history.csv (version {accepted_row['version']})"
        baseline["version"] = accepted_row["version"]
        baseline["accuracy"] = float(accepted_row["accuracy"])
        baseline["f1_macro"] = float(accepted_row["f1_macro"])
        baseline["regression_pass_count"] = int(accepted_row["regression_pass_count"])
        baseline["regression_below_gate_count"] = int(accepted_row["regression_below_gate_count"])
    else:
        notes.append(
            "No accepted row found in benchmark/history.csv (missing or empty) -- "
            "falling back to the highest-versioned regression_check_output.txt on disk."
        )

    # Phrase-level detail always comes from a saved txt dump -- history.csv
    # never stores it.
    txt_version, txt_path = find_latest_regression_txt()
    if txt_path is None:
        notes.append(
            "No benchmark/1.X/regression_check_output.txt found on disk at all -- "
            "per-phrase regression checks (previously-passing-now-failing, "
            "previously-above-gate-now-below) cannot run this time."
        )
    else:
        parsed = parse_regression_txt(txt_path)
        baseline["phrase_failures"] = parsed["failures"]
        baseline["phrase_below_gate"] = parsed["below_gate"]
        if accepted_row is None:
            baseline["source"] = f"benchmark/{txt_version}/regression_check_output.txt"
            baseline["version"] = txt_version
            baseline["regression_pass_count"] = parsed["pass_count"]
            baseline["regression_below_gate_count"] = parsed["below_gate_count"]
            acc, f1 = parse_bk_md_for_eval_numbers(txt_version)
            if acc is not None:
                baseline["accuracy"] = acc
                baseline["f1_macro"] = f1
            else:
                notes.append(
                    f"No 'Validation Accuracy'/'Validation F1 Macro' lines found in "
                    f"benchmark/{txt_version}/BKv{txt_version}.md -- aggregate "
                    f"accuracy/f1 regression check will be skipped this run."
                )
        elif txt_version != baseline["version"]:
            notes.append(
                f"Note: aggregate baseline comes from history.csv's accepted "
                f"v{baseline['version']} row, but the phrase-level baseline comes from "
                f"benchmark/{txt_version}/regression_check_output.txt (the highest "
                f"non-rejected version with a saved txt dump) -- these may not be the "
                f"exact same round if a txt dump is missing for the accepted version."
            )

    return baseline, notes


def evaluate_regressions(eval_results, regression_results, baseline, all_texts):
    """Pure comparison logic, factored out of run_gate() so it can be unit
    tested with synthetic eval/regression/baseline data (see
    tests/test_gate.py) without needing a real model loaded. Returns a list
    of human-readable problem strings; empty means no regression detected."""
    problems = []

    if baseline["accuracy"] is not None:
        if eval_results["accuracy"] < baseline["accuracy"]:
            problems.append(
                f"Aggregate accuracy dropped: {baseline['accuracy']:.4f} "
                f"(baseline, v{baseline['version']}) -> {eval_results['accuracy']:.4f} (current)"
            )
        if eval_results["f1_macro"] < baseline["f1_macro"]:
            problems.append(
                f"Aggregate f1_macro dropped: {baseline['f1_macro']:.4f} "
                f"(baseline, v{baseline['version']}) -> {eval_results['f1_macro']:.4f} (current)"
            )

    baseline_failure_texts = set(baseline["phrase_failures"].keys())
    baseline_below_gate_texts = set(baseline["phrase_below_gate"].keys())
    baseline_passed_texts = set(all_texts) - baseline_failure_texts
    baseline_accepted_texts = baseline_passed_texts - baseline_below_gate_texts

    current_by_text = {r["text"]: r for r in regression_results["records"]}

    newly_failing = []
    newly_below_gate = []
    for text in all_texts:
        current = current_by_text.get(text)
        if current is None:
            continue
        if text in baseline_passed_texts and not current["passed"]:
            newly_failing.append((text, baseline["phrase_failures"].get(text), current))
        elif text in baseline_accepted_texts and current["passed"] and not current["accepted"]:
            newly_below_gate.append((text, baseline["phrase_below_gate"].get(text), current))

    if newly_failing:
        problems.append(f"{len(newly_failing)} regression-suite phrase(s) newly FAIL:")
        for text, _old, cur in newly_failing:
            problems.append(
                f"    [{cur['expected_intent']} -> {cur['predicted_intent']}] "
                f"conf={cur['confidence']:.3f} margin={cur['margin']:.3f}  "
                f"(previously passed)  {text}"
            )

    if newly_below_gate:
        problems.append(
            f"{len(newly_below_gate)} regression-suite phrase(s) newly fall BELOW the "
            f"production gate (previously cleared it):"
        )
        for text, _old, cur in newly_below_gate:
            problems.append(
                f"    [{cur['expected_intent']}] conf={cur['confidence']:.3f} "
                f"margin={cur['margin']:.3f}  {text}"
            )

    return problems


def run_gate():
    tokenizer, model, id2label = load_model()
    eval_results = eval_mod.run(tokenizer=tokenizer, model=model, id2label=id2label)
    regression_results = regression_check.run(tokenizer=tokenizer, model=model, id2label=id2label)

    baseline, baseline_notes = build_baseline()
    all_texts = _all_suite_texts()
    problems = evaluate_regressions(eval_results, regression_results, baseline, all_texts)
    passed = len(problems) == 0

    return {
        "passed": passed,
        "problems": problems,
        "baseline": baseline,
        "baseline_notes": baseline_notes,
        "eval": eval_results,
        "regression": regression_results,
    }


def append_history_row(result, version, model_backup_ref, dataset_row_count=None, split_seed=42, notes=""):
    row = {
        "version": version,
        "dataset_row_count": dataset_row_count if dataset_row_count is not None else "",
        "split_seed": split_seed,
        "accuracy": result["eval"]["accuracy"],
        "f1_macro": result["eval"]["f1_macro"],
        "regression_pass_count": result["regression"]["passed"],
        "regression_below_gate_count": result["regression"]["below_gate_count"],
        "status": "accepted",
        "model_backup_ref": model_backup_ref,
        "notes": notes,
    }
    file_exists = os.path.exists(HISTORY_CSV)
    with open(HISTORY_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Retrain-safety gate: run eval.py + regression_check.py against the "
            "current model/, compare against the last known-good result, exit "
            "non-zero on any regression. See this file's module docstring for the "
            "full workflow (step 9.5 of CLAUDE.md's Retraining section)."
        )
    )
    parser.add_argument("--json", metavar="PATH", help="Write a structured JSON record of this run to PATH.")
    parser.add_argument(
        "--append-history",
        action="store_true",
        help="On a clean (passing) run, append a new accepted row to benchmark/history.csv.",
    )
    parser.add_argument("--version", help="Version string for --append-history, e.g. 1.14")
    parser.add_argument("--model-backup-ref", help="model_backup_ref value for --append-history")
    parser.add_argument(
        "--dataset-row-count",
        type=int,
        help="dataset_row_count value for --append-history (defaults to len(data/intents.csv) rows)",
    )
    parser.add_argument("--split-seed", type=int, default=42, help="split_seed value for --append-history")
    parser.add_argument("--notes", default="", help="Free-text notes value for --append-history")
    args = parser.parse_args()

    result = run_gate()

    print("=== benchmark/gate.py ===")
    print(f"Baseline source: {result['baseline']['source']}")
    for note in result["baseline_notes"]:
        print(f"  NOTE: {note}")
    print()
    print(
        f"Current:  accuracy={result['eval']['accuracy']:.4f}  "
        f"f1_macro={result['eval']['f1_macro']:.4f}  "
        f"regression={result['regression']['passed']}/{result['regression']['total']}  "
        f"below_gate={result['regression']['below_gate_count']}"
    )
    if result["baseline"]["accuracy"] is not None:
        print(
            f"Baseline: accuracy={result['baseline']['accuracy']:.4f}  "
            f"f1_macro={result['baseline']['f1_macro']:.4f}  "
            f"regression={result['baseline']['regression_pass_count']}/"
            f"{result['regression']['total']}  "
            f"below_gate={result['baseline']['regression_below_gate_count']}"
        )
    print()

    if result["passed"]:
        print("No regression detected. Safe to accept this model.")
    else:
        print(f"REGRESSION DETECTED ({len(result['problems'])} issue(s)):")
        for p in result["problems"]:
            print(f"  - {p}" if not p.startswith("    ") else p)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print(f"\nStructured results written to {args.json}")

    if result["passed"] and args.append_history:
        if not args.version or not args.model_backup_ref:
            print(
                "\n--append-history requires --version and --model-backup-ref; "
                "skipping history.csv append."
            )
        else:
            dataset_row_count = args.dataset_row_count
            if dataset_row_count is None:
                intents_csv = os.path.join(PROJECT_ROOT, "data", "intents.csv")
                if os.path.exists(intents_csv):
                    with open(intents_csv, encoding="utf-8") as f:
                        dataset_row_count = sum(1 for _ in csv.DictReader(f))
            append_history_row(
                result,
                version=args.version,
                model_backup_ref=args.model_backup_ref,
                dataset_row_count=dataset_row_count,
                split_seed=args.split_seed,
                notes=args.notes,
            )
            print(f"Appended accepted row for v{args.version} to benchmark/history.csv")

    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
