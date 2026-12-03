"""
Touches the real seed data/hospital.db (flow_state table) — same deliberate
exception as test_db.py and test_refill_flow.py.
"""
import pytest

from chatbot.persistent_dict import PersistentDict


def _fresh(suffix: str) -> str:
    return f"test-persistent-dict-{suffix}"


def test_set_then_get_roundtrip():
    d = PersistentDict("test_flow_a")
    sid = _fresh("roundtrip")
    d[sid] = {"state": "await_x", "n": 3}
    assert d[sid] == {"state": "await_x", "n": 3}
    d.pop(sid, None)


def test_get_missing_key_returns_default():
    d = PersistentDict("test_flow_a")
    assert d.get("no-such-session", "fallback") == "fallback"


def test_getitem_missing_key_raises():
    d = PersistentDict("test_flow_a")
    with pytest.raises(KeyError):
        d["no-such-session"]


def test_contains():
    d = PersistentDict("test_flow_a")
    sid = _fresh("contains")
    assert sid not in d
    d[sid] = {"state": "x"}
    assert sid in d
    d.pop(sid, None)
    assert sid not in d


def test_pop_returns_value_and_removes_it():
    d = PersistentDict("test_flow_a")
    sid = _fresh("pop")
    d[sid] = {"state": "y"}
    popped = d.pop(sid, None)
    assert popped == {"state": "y"}
    assert sid not in d


def test_pop_missing_key_returns_default():
    d = PersistentDict("test_flow_a")
    assert d.pop("no-such-session", "default-val") == "default-val"


def test_overwrite_existing_key():
    d = PersistentDict("test_flow_a")
    sid = _fresh("overwrite")
    d[sid] = {"state": "first"}
    d[sid] = {"state": "second"}
    assert d[sid] == {"state": "second"}
    d.pop(sid, None)


def test_different_flow_types_are_isolated():
    a = PersistentDict("test_flow_a")
    b = PersistentDict("test_flow_b")
    sid = _fresh("isolation")
    a[sid] = {"owner": "a"}
    assert sid not in b
    a.pop(sid, None)
