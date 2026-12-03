import os
os.environ.setdefault("DB_ENCRYPTION_KEY", "s6Td1gUzUjZLZUh5ZxDX_h6vCgkCxDspb2lYm-8PW3A=")

from cryptography.fernet import Fernet
from chatbot.crypto import encrypt, decrypt, _UNDECRYPTABLE_MSG


def test_round_trip():
    assert decrypt(encrypt("مرحبا، أبغى أحجز موعد")) == "مرحبا، أبغى أحجز موعد"


def test_encrypted_value_does_not_contain_plaintext():
    ciphertext = encrypt("رقم جوالي 0512345678")
    assert "0512345678" not in ciphertext
    assert "رقم جوالي" not in ciphertext


def test_none_passes_through_unchanged():
    assert encrypt(None) is None
    assert decrypt(None) is None


def test_pre_encryption_plaintext_rows_fail_open_on_decrypt():
    # Rows written before this encryption pass existed are still plaintext
    # in the DB — decrypt() must return them as-is, not raise, so old
    # chat_feedback history doesn't become unreadable.
    assert decrypt("مرحبا") == "مرحبا"


def test_same_input_encrypts_differently_each_time():
    # Fernet includes a random IV/nonce per call — two identical messages
    # must not produce identical ciphertext (would otherwise leak that two
    # patients said the exact same thing).
    assert encrypt("نفس الرسالة") != encrypt("نفس الرسالة")


# Found live (2026-10-16, 6-agent QA sweep, agent 4): rows encrypted under a
# DB_ENCRYPTION_KEY that was later rotated also raise InvalidToken (wrong
# key, not "never encrypted") — the old fallback returned that raw
# ciphertext as if it were real content, giving staff no way to tell
# "garbled but harmless legacy plaintext" apart from "garbled and lost".
def test_rotated_key_ciphertext_returns_clear_undecryptable_message():
    old_key = Fernet.generate_key()
    token_from_old_key = Fernet(old_key).encrypt("رسالة مشفرة بمفتاح قديم".encode()).decode()
    assert decrypt(token_from_old_key) == _UNDECRYPTABLE_MSG


def test_genuine_legacy_plaintext_still_passes_through_unchanged():
    # Must not regress the original fallback this one builds on: real
    # pre-encryption plaintext that doesn't look like a Fernet token at all.
    assert decrypt("شكوى تجريبية من مريض") == "شكوى تجريبية من مريض"
