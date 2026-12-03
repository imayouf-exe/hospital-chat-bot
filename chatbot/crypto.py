import os

from cryptography.fernet import Fernet, InvalidToken

_ENV_VAR = "DB_ENCRYPTION_KEY"


def _key() -> bytes:
    key = os.environ.get(_ENV_VAR)
    if not key:
        raise RuntimeError(f"{_ENV_VAR} is not set — see .env")
    return key.encode()


def encrypt(text: str | None) -> str | None:
    """Encrypts a value for storage. None passes through unchanged (a NULL
    column value is not the same as an empty encrypted string)."""
    if text is None:
        return None
    return Fernet(_key()).encrypt(text.encode()).decode()


_UNDECRYPTABLE_MSG = "[تعذر فك التشفير — البيانات غير قابلة للاسترجاع]"


def decrypt(value: str | None) -> str | None:
    """Decrypts a value read back from storage. Rows written before this
    encryption pass existed are still plaintext in the DB — InvalidToken from
    those falls back to returning the raw value as-is rather than raising,
    so pre-existing chat_feedback history doesn't become unreadable.

    Found live (2026-10-16, 6-agent QA sweep, agent 4): that same fallback
    also silently swallowed a SECOND, different case — rows genuinely
    encrypted under a DB_ENCRYPTION_KEY that was later rotated. Those also
    raise InvalidToken (wrong key, not "never encrypted"), but the old
    behavior returned the raw ciphertext as if it were real content, with no
    way for staff to tell "garbled but harmless legacy plaintext" apart from
    "garbled and permanently lost". Fernet tokens are urlsafe-base64 and, in
    practice, every one starts with "gAAAAA" (fixed version byte + the
    current-era Unix timestamp range) — genuine freeform feedback text
    coincidentally starting with that exact prefix is negligible, so this is
    a reliable signal to tell the two cases apart without a schema/data
    migration. The 346 affected rows' actual content is not recoverable —
    the key that encrypted them is gone — this only stops them from being
    mistaken for readable text."""
    if value is None:
        return None
    try:
        return Fernet(_key()).decrypt(value.encode()).decode()
    except InvalidToken:
        if value.startswith("gAAAAA"):
            return _UNDECRYPTABLE_MSG
        return value
