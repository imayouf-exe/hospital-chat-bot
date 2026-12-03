from chatbot.persistent_dict import PersistentDict

_MAX_TURNS = 8  # 4 user + 4 bot messages
_sessions = PersistentDict('conversation')


def add_turn(session_id: str, role: str, text: str, intent: str | None = None) -> None:
    history = _sessions.get(session_id, [])
    history.append({'role': role, 'text': text, 'intent': intent})
    _sessions[session_id] = history[-_MAX_TURNS:]


def get_history(session_id: str) -> list[dict]:
    return _sessions.get(session_id, [])
