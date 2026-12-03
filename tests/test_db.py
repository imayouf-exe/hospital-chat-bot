"""
Touches the real seed data/hospital.db — a deliberate, bounded exception to
the rest of the suite's DB-free pattern, since this fix is specifically
about scoring against real FAQ content.
"""
from unittest.mock import MagicMock, patch

import chatbot.db as db
from chatbot.db import (
    search_faq_ranked, normalize_phone, is_valid_saudi_mobile, day_in_range,
    reap_stale_flow_state, get_db, faq_embedding_near_misses,
    intent_embedding_near_miss, faq_semantic_context,
)


def test_natural_phrasing_clears_faq_threshold():
    # regression: a natural, elaborated question used to score 0.5257
    # (below the 0.65 threshold) against a real, on-topic FAQ entry, because
    # overlap was measured against the question+answer blob instead of the
    # question alone
    results = search_faq_ranked('هل يوجد موقف سيارات مجاني للزوار وكم يستوعب؟', limit=1)
    assert results[0]['score'] >= 0.65


def test_another_natural_phrasing_clears_threshold():
    results = search_faq_ranked('عندكم واي فاي مجاني بصراحة ولا لازم اشترك بشيء؟', limit=1)
    assert results[0]['score'] >= 0.65


def test_unrelated_long_message_does_not_false_positive():
    results = search_faq_ranked(
        'أبغى أعرف كيف أقدر أتواصل مع قسم الشكاوى بخصوص تجربتي في العيادة أمس '
        'لأن الموظف كان غير متعاون',
        limit=1,
    )
    assert results[0]['score'] < 0.65


def test_existing_working_case_still_works():
    results = search_faq_ranked('كم تكلفة الاستشارة', limit=1)
    assert results[0]['score'] >= 0.65


def test_normalize_phone_eastern_arabic_digits():
    assert normalize_phone('٠٥٠١٢٣٤٥٦٧') == '0501234567'


def test_normalize_phone_international_prefix():
    assert normalize_phone('+966501234567') == '0501234567'
    assert normalize_phone('966501234567') == '0501234567'
    assert normalize_phone('00966501234567') == '0501234567'


def test_normalize_phone_local_format_unchanged():
    assert normalize_phone('0501234567') == '0501234567'


def test_normalize_phone_all_variants_converge():
    variants = ['0501234567', '٠٥٠١٢٣٤٥٦٧', '+966501234567', '00966501234567']
    assert len({normalize_phone(v) for v in variants}) == 1


# regression (2026-10-19): every phone-collecting step only checked digit
# COUNT (9-10), not shape — "123456789" (9 digits, no real '5' mobile
# prefix) passed straight through and got stored as a confirmed booking's
# contact number, with no real number for reception to call back.
def test_is_valid_saudi_mobile_accepts_real_shapes():
    assert is_valid_saudi_mobile('0501234567') is True   # local, leading zero
    assert is_valid_saudi_mobile('501234567') is True    # local, zero omitted


def test_is_valid_saudi_mobile_rejects_wrong_count_and_count_only_garbage():
    assert is_valid_saudi_mobile('123456789') is False   # 9 digits, not a mobile number at all
    assert is_valid_saudi_mobile('1234567890') is False  # 10 digits, same problem
    assert is_valid_saudi_mobile('050123456') is False   # 9 digits but '0'+8, not a real shape
    assert is_valid_saudi_mobile('05012345678') is False  # 11 digits
    assert is_valid_saudi_mobile('') is False


def test_is_valid_saudi_mobile_accepts_normalized_international_input():
    assert is_valid_saudi_mobile(normalize_phone('+966501234567')) is True
    assert is_valid_saudi_mobile(normalize_phone('٠٥٠١٢٣٤٥٦٧')) is True


# day_in_range() had no direct unit tests of its own (round-2 dynamic-
# handler sweep, 2026-10-20) even though ui/app.js's dayInRange() is a
# hand-duplicated copy that must stay in sync with this exact contract.
def test_day_in_range_plain_list_and_all_day():
    assert day_in_range('الأحد، الثلاثاء، الخميس', 'الثلاثاء') is True
    assert day_in_range('الأحد، الثلاثاء، الخميس', 'الاثنين') is False
    assert day_in_range('جميع الأيام', 'السبت') is True
    assert day_in_range('', 'السبت') is True


def test_day_in_range_dash_range_forward_and_wraparound():
    assert day_in_range('الأحد — الخميس', 'الثلاثاء') is True
    assert day_in_range('الأحد — الخميس', 'الجمعة') is False
    # wraps past Saturday back to the start of the week
    assert day_in_range('الجمعة — الاثنين', 'السبت') is True
    assert day_in_range('الجمعة — الاثنين', 'الثلاثاء') is False


def test_day_in_range_accepts_en_dash_and_ascii_hyphen():
    assert day_in_range('الأحد – الخميس', 'الثلاثاء') is True   # en dash
    assert day_in_range('الأحد - الخميس', 'الثلاثاء') is True   # ascii hyphen


def test_day_in_range_mixed_comma_and_range_not_supported():
    # Checked, not a bug: day_in_range()'s own docstring only documents
    # 'جميع الأيام', a single day, or a single em/en-dash range as valid
    # Available_Days shapes -- a comma-list mixed with a range in the same
    # string (never produced by the real seed data) isn't part of that
    # contract, so a day that's only covered by the range component (not
    # directly listed) correctly falls through to False rather than
    # silently guessing. A day that IS directly listed still matches via
    # the plain substring check regardless.
    assert day_in_range('الأحد، الثلاثاء — الخميس', 'الأربعاء') is False
    assert day_in_range('الأحد، الثلاثاء — الخميس', 'الأحد') is True


def test_day_in_range_malformed_dash_fails_safe():
    # A dash present but one side isn't a real weekday name (typo, stray
    # trailing dash, free text) must not be guessed at -- len(parts) == 2
    # with a non-weekday part falls through to False rather than matching
    # anything. Uses a day that isn't itself a substring of the malformed
    # text (the plain substring check above this branch would otherwise
    # short-circuit True before the dash-parsing even runs).
    assert day_in_range('الأحد — ', 'الثلاثاء') is False
    assert day_in_range(' — الخميس', 'الأحد') is False
    assert day_in_range('يوم غير محدد', 'الأحد') is False


# Found live (2026-10-20, round-2 Category 2 concurrency investigation):
# the stale-flow-state reap used to run inline inside _ensure_flow_state_table(),
# gated by a plain module-level global flag -- not per-connection despite
# that function's own comment claiming "once per new connection" -- so it
# only ever fired once per PROCESS lifetime. Confirmed live: a second
# thread with its own genuinely new SQLite connection (threading.local())
# calling get_db() did not reap a deliberately stale row. Fixed by pulling
# the reap into its own function, run on a fixed interval by api/app.py's
# APScheduler job instead (same pattern as chatbot/followup.py's scan),
# independent of connection lifecycle entirely.
def test_reap_stale_flow_state_deletes_only_rows_past_the_cutoff():
    conn = get_db()
    conn.execute(
        "INSERT INTO flow_state (session_id, flow_type, state_json, updated_at) "
        "VALUES ('test-reap-stale-1', 'booking', '{}', datetime('now', '-3 day'))"
    )
    conn.execute(
        "INSERT INTO flow_state (session_id, flow_type, state_json, updated_at) "
        "VALUES ('test-reap-fresh-1', 'booking', '{}', CURRENT_TIMESTAMP)"
    )
    conn.commit()

    deleted = reap_stale_flow_state(max_age_days=1)
    assert deleted >= 1

    remaining = {
        r['session_id'] for r in conn.execute(
            "SELECT session_id FROM flow_state WHERE session_id IN ('test-reap-stale-1', 'test-reap-fresh-1')"
        ).fetchall()
    }
    assert remaining == {'test-reap-fresh-1'}

    conn.execute("DELETE FROM flow_state WHERE session_id = 'test-reap-fresh-1'")
    conn.commit()


def test_reap_stale_flow_state_works_from_a_brand_new_thread_and_connection():
    # The actual bug was that a brand-new thread's brand-new SQLite
    # connection (get_db() via threading.local()) never re-triggered the
    # old inline reap, since it was gated by a process-wide, not
    # per-connection, flag. reap_stale_flow_state() has no such gate at all
    # now -- it must work identically regardless of which thread/connection
    # calls it, confirmed here from a thread that has never called get_db()
    # before.
    import threading as _threading

    conn = get_db()
    conn.execute(
        "INSERT INTO flow_state (session_id, flow_type, state_json, updated_at) "
        "VALUES ('test-reap-stale-2', 'booking', '{}', datetime('now', '-3 day'))"
    )
    conn.commit()

    result = {}

    def from_new_thread():
        c = get_db()  # a genuinely new connection, first use in this thread
        result['deleted'] = reap_stale_flow_state(max_age_days=1)
        result['remaining'] = c.execute(
            "SELECT 1 FROM flow_state WHERE session_id = 'test-reap-stale-2'"
        ).fetchone()

    t = _threading.Thread(target=from_new_thread)
    t.start()
    t.join()

    assert result['deleted'] >= 1
    assert result['remaining'] is None


def _reset_embedding_singleton():
    db._embedding_model = None
    db._embedding_model_load_failed = False
    db._faq_embedding_cache = {'key': None, 'ids': None, 'vectors': None}


def test_faq_embedding_near_misses_degrades_to_empty_when_model_unavailable():
    # The embedding model is an optional, purely additive enhancement (see
    # the module-level note above faq_embedding_near_misses in db.py) --
    # its absence (missing dependency, no network on first use) must never
    # raise or affect anything else. Simulate that by making the lazy
    # loader itself fail, same as sentence_transformers not being
    # importable at all.
    _reset_embedding_singleton()
    with patch("chatbot.db._get_embedding_model", return_value=None):
        assert faq_embedding_near_misses("أي رسالة") == []
    _reset_embedding_singleton()


def test_faq_embedding_near_misses_returns_high_similarity_candidates_only():
    # Mocked model: deterministic fake vectors instead of a real downloaded
    # model, so this test runs fast and offline. Two FAQ rows get
    # orthogonal-ish fake vectors; the query is engineered to be close to
    # one and far from the other, confirming min_similarity filtering and
    # the shape of the returned candidates.
    _reset_embedding_singleton()
    import numpy as np

    rows = get_db().execute("SELECT id, question FROM faq ORDER BY id LIMIT 2").fetchall()
    ids = [r['id'] for r in rows]

    fake_model = MagicMock()

    def fake_encode(texts, normalize_embeddings=True):
        # First FAQ question (and anything matching it) -> [1, 0];
        # everything else -> [0, 1]. A real embedding model would never be
        # this crude, but this test only needs to confirm the wiring
        # (caching, similarity scan, min_similarity filter), not real
        # semantic quality -- that was validated manually against the real
        # model and real FAQ data before this was wired up at all.
        return np.array([[1.0, 0.0] if t == db._normalize(rows[0]['question']) else [0.0, 1.0] for t in texts])

    fake_model.encode.side_effect = fake_encode

    with patch("chatbot.db._get_embedding_model", return_value=fake_model):
        results = faq_embedding_near_misses(rows[0]['question'], limit=5, min_similarity=0.5)

    assert len(results) == 1
    assert results[0]['id'] == ids[0]
    assert results[0]['similarity'] == 1.0
    _reset_embedding_singleton()


def test_faq_embedding_near_misses_skips_a_row_deleted_between_its_two_internal_queries():
    # Found live (2026-10-20, QA sweep, High finding 3): _faq_question_
    # vectors()'s cached (ids, vectors) and the separate rows_by_id SELECT a
    # few lines later in faq_embedding_near_misses() aren't snapshotted
    # together -- a concurrent staff FAQ delete landing in that window used
    # to raise an uncaught KeyError, propagating to a raw 500 for an
    # unrelated patient's ordinary chat turn. Simulates the race directly:
    # force the cache to hold an id (999999) that genuinely doesn't exist in
    # the live `faq` table (as if it existed a moment ago and was just
    # deleted), and confirm it's skipped gracefully rather than crashing.
    _reset_embedding_singleton()
    import numpy as np

    real_row = get_db().execute("SELECT id FROM faq ORDER BY id LIMIT 1").fetchone()
    real_id = real_row['id']

    fake_model = MagicMock()
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True: np.array([[1.0, 0.0]])
    db._embedding_model = fake_model
    db._embedding_model_load_failed = False
    db._faq_embedding_cache = {
        'key': 'forced-stale-for-test',
        'ids': [999999, real_id],
        'vectors': np.array([[1.0, 0.0], [0.0, 1.0]]),
    }

    results = faq_embedding_near_misses('أي رسالة', limit=3, min_similarity=0.5)

    assert all(r['id'] != 999999 for r in results)
    _reset_embedding_singleton()


# Added 2026-10-29 (RAG improvement pass) -- faq_semantic_context() shares
# _faq_semantic_matches()/the embedding singleton with faq_embedding_near_
# misses() above, so these tests mirror that function's own (same mocking
# pattern, same _reset_embedding_singleton() helper) rather than re-deriving
# a new one.
def test_faq_semantic_context_degrades_to_empty_when_model_unavailable():
    _reset_embedding_singleton()
    with patch("chatbot.db._get_embedding_model", return_value=None):
        assert faq_semantic_context("أي رسالة") == []
    _reset_embedding_singleton()


def test_faq_semantic_context_returns_question_and_answer_above_threshold():
    _reset_embedding_singleton()
    import numpy as np

    rows = get_db().execute("SELECT id, question, answer FROM faq ORDER BY id LIMIT 2").fetchall()

    fake_model = MagicMock()

    def fake_encode(texts, normalize_embeddings=True):
        return np.array([[1.0, 0.0] if t == db._normalize(rows[0]['question']) else [0.0, 1.0] for t in texts])

    fake_model.encode.side_effect = fake_encode

    with patch("chatbot.db._get_embedding_model", return_value=fake_model):
        results = faq_semantic_context(rows[0]['question'], top_k=5, min_similarity=0.5)

    assert len(results) == 1
    assert results[0]['id'] == rows[0]['id']
    assert results[0]['question'] == rows[0]['question']
    assert results[0]['answer'] == rows[0]['answer']
    assert results[0]['similarity'] == 1.0
    _reset_embedding_singleton()


def test_faq_semantic_context_empty_below_threshold():
    # A query that's equally (un)similar to everything, with a threshold
    # neither side clears, should return nothing -- not the top-k anyway.
    _reset_embedding_singleton()
    import numpy as np

    fake_model = MagicMock()
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True: np.array([[0.1, 0.1]])

    with patch("chatbot.db._get_embedding_model", return_value=fake_model):
        results = faq_semantic_context("رسالة غير ذات صلة بأي شيء", top_k=3, min_similarity=0.9)

    assert results == []
    _reset_embedding_singleton()


def test_faq_semantic_context_skips_a_row_deleted_between_its_two_internal_queries():
    # Same TOCTOU shape as faq_embedding_near_misses's own regression test
    # above -- both functions now share _faq_semantic_matches(), but each
    # does its own separate row lookup, so each needs its own guard verified.
    _reset_embedding_singleton()
    import numpy as np

    real_row = get_db().execute("SELECT id FROM faq ORDER BY id LIMIT 1").fetchone()
    real_id = real_row['id']

    fake_model = MagicMock()
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True: np.array([[1.0, 0.0]])
    db._embedding_model = fake_model
    db._embedding_model_load_failed = False
    db._faq_embedding_cache = {
        'key': 'forced-stale-for-test',
        'ids': [999999, real_id],
        'vectors': np.array([[1.0, 0.0], [0.0, 1.0]]),
    }

    results = faq_semantic_context('أي رسالة', top_k=3, min_similarity=0.5)

    assert all(r['id'] != 999999 for r in results)
    _reset_embedding_singleton()


def _reset_intent_exemplar_cache():
    db._embedding_model = None
    db._embedding_model_load_failed = False
    db._intent_exemplar_cache = {'key': None, 'intents': None, 'vectors': None}


def test_intent_embedding_near_miss_degrades_to_none_when_model_unavailable():
    # Same optional/additive contract as faq_embedding_near_misses above --
    # must never raise or affect the chat pipeline if the model is missing.
    _reset_intent_exemplar_cache()
    with patch("chatbot.db._get_embedding_model", return_value=None):
        assert intent_embedding_near_miss("أي رسالة", "greeting") is None
    _reset_intent_exemplar_cache()


def test_intent_embedding_near_miss_flags_low_similarity_despite_prediction():
    # Mocked model: every real data/train_split.csv exemplar encodes to
    # [1, 0]; the one query string (never a real training row) encodes to
    # [0, 1] -- orthogonal, similarity 0.0, well below the 0.55 default --
    # the "AraBERT predicted this, but the embedding signal disagrees" case.
    _reset_intent_exemplar_cache()
    import numpy as np
    query_n = db._normalize("رسالة غريبة جداً لا تشبه أي شيء")

    fake_model = MagicMock()
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True: np.array(
        [[0.0, 1.0] if t == query_n else [1.0, 0.0] for t in texts]
    )

    with patch("chatbot.db._get_embedding_model", return_value=fake_model):
        result = intent_embedding_near_miss("رسالة غريبة جداً لا تشبه أي شيء", "greeting")

    assert result is not None
    assert result["intent"] == "greeting"
    assert result["similarity"] < 0.55
    _reset_intent_exemplar_cache()


def test_intent_embedding_near_miss_returns_none_for_high_similarity():
    # Nothing to flag -- the embedding signal agrees with AraBERT.
    _reset_intent_exemplar_cache()
    import numpy as np

    fake_model = MagicMock()
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True: np.array([[1.0, 0.0]] * len(texts))

    with patch("chatbot.db._get_embedding_model", return_value=fake_model):
        result = intent_embedding_near_miss("أي رسالة", "greeting")

    assert result is None
    _reset_intent_exemplar_cache()


def test_intent_embedding_near_miss_returns_none_for_unknown_intent():
    _reset_intent_exemplar_cache()
    import numpy as np

    fake_model = MagicMock()
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True: np.array([[1.0, 0.0]] * len(texts))

    with patch("chatbot.db._get_embedding_model", return_value=fake_model):
        result = intent_embedding_near_miss("أي رسالة", "not_a_real_intent")

    assert result is None
    _reset_intent_exemplar_cache()


def test_intent_embedding_near_miss_cache_invalidates_on_file_mtime_change():
    # data/train_split.csv is a static file only touched at retrain time --
    # keyed by mtime (cheap mtime check) rather than a live SELECT the way
    # faq rows are, since this file has no DB-side change notification.
    _reset_intent_exemplar_cache()
    import numpy as np

    fake_model = MagicMock()
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True: np.array([[1.0, 0.0]] * len(texts))

    with patch("chatbot.db._get_embedding_model", return_value=fake_model):
        with patch("os.path.getmtime", return_value=111.0):
            intent_embedding_near_miss("أي رسالة", "greeting")
            first_key = db._intent_exemplar_cache['key']

        with patch("os.path.getmtime", return_value=222.0):
            intent_embedding_near_miss("أي رسالة", "greeting")
            second_key = db._intent_exemplar_cache['key']

    assert first_key == 111.0
    assert second_key == 222.0
    _reset_intent_exemplar_cache()
