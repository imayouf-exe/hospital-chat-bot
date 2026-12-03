import json

from chatbot.db import get_db

_MISSING = object()


class PersistentDict:
    """SQLite-backed, dict-like store for one flow's session state — same
    get/set/pop/contains interface as the plain module-level dicts this
    replaces, so booking_flow.py/refill_flow.py/session_store.py needed no
    logic changes beyond the assignment. Values must be JSON-serializable
    (every value stored by those modules already is: str/int/bool/None and
    nested dicts/lists of the same). Backed by flow_state(session_id,
    flow_type) — state now survives a server restart."""

    def __init__(self, flow_type: str):
        self.flow_type = flow_type

    def get(self, key: str, default=None):
        row = get_db().execute(
            "SELECT state_json FROM flow_state WHERE session_id = ? AND flow_type = ?",
            (key, self.flow_type),
        ).fetchone()
        return json.loads(row["state_json"]) if row else default

    def __getitem__(self, key: str):
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __setitem__(self, key: str, value) -> None:
        db = get_db()
        db.execute(
            "INSERT INTO flow_state (session_id, flow_type, state_json, updated_at) "
            "VALUES (?, ?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(session_id, flow_type) DO UPDATE SET "
            "state_json = excluded.state_json, updated_at = CURRENT_TIMESTAMP",
            (key, self.flow_type, json.dumps(value)),
        )
        db.commit()

    def __contains__(self, key: str) -> bool:
        row = get_db().execute(
            "SELECT 1 FROM flow_state WHERE session_id = ? AND flow_type = ?",
            (key, self.flow_type),
        ).fetchone()
        return row is not None

    def pop(self, key: str, default=None):
        value = self.get(key, default)
        db = get_db()
        db.execute(
            "DELETE FROM flow_state WHERE session_id = ? AND flow_type = ?",
            (key, self.flow_type),
        )
        db.commit()
        return value
