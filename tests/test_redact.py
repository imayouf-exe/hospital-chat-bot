from chatbot.redact import redact_pii, _MASK, _MASK_EN


def test_redacts_national_id():
    out = redact_pii('هويتي رقم 1234567890 وأبي أعرف نتيجتي')
    assert '1234567890' not in out
    assert _MASK in out


def test_redacts_phone_number():
    out = redact_pii('رقم جوالي 0501234567 اتصل فيني')
    assert '0501234567' not in out
    assert _MASK in out


def test_redacts_email():
    out = redact_pii('ايميلي test.user@example.com للتواصل')
    assert 'test.user@example.com' not in out
    assert _MASK in out


def test_redacts_name_after_self_intro():
    out = redact_pii('اسمي أحمد الغامدي وأبي أعرف موعدي')
    assert 'أحمد' not in out
    assert 'الغامدي' not in out
    assert _MASK in out
    # the sentence after the name should survive, not get swallowed
    assert 'أعرف موعدي' in out


def test_unrelated_sentence_passes_through_unchanged():
    text = 'متى تفتح الصيدلية اليوم'
    assert redact_pii(text) == text


def test_empty_string():
    assert redact_pii('') == ''


def test_redacts_english_name_after_self_intro():
    # regression: an English "My name is X" leaked the name untouched, since
    # the original pattern only recognized the Arabic "اسمي" trigger
    out = redact_pii('My name is Ahmed Alghamdi and my ID is 1234567890')
    assert 'Ahmed' not in out
    assert 'Alghamdi' not in out
    assert _MASK_EN in out
    assert '1234567890' not in out
    assert _MASK in out  # the ID still caught by the numeric pattern


def test_redacts_english_name_case_insensitive():
    assert 'Sara' not in redact_pii("i'm Sara and I need help")
    assert 'John' not in redact_pii('I AM John Smith, calling about a bill')


def test_english_unrelated_sentence_passes_through_unchanged():
    text = 'What time does the pharmacy open today'
    assert redact_pii(text) == text
