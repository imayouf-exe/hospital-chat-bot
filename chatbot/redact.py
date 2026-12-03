import re

_ID_PATTERN = re.compile(r'(?<!\d)[12]\d{9}(?!\d)')
_PHONE_PATTERN = re.compile(r'(?<!\d)(?:\+?966|0)?5\d{8}(?!\d)')
_EMAIL_PATTERN = re.compile(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b')
_NAME_INTRO_PATTERN = re.compile(r'(اسمي|انا اسمي|أنا اسمي|الاسم)\s+([؀-ۿ]+(?:\s+[؀-ۿ]+){0,1})')
_NAME_INTRO_PATTERN_EN = re.compile(
    r"\b(my name is|i am|i'm)\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,1})", re.IGNORECASE
)
_MASK = '[بيانات محذوفة]'
_MASK_EN = '[REDACTED]'

# Eastern Arabic-Indic digits (٠-٩) aren't \d-equivalent to the ID/phone
# regexes above — found live (2026-10-16, 6-agent QA sweep, agent 5): a
# phone/ID typed in Eastern digits sailed through to Gemini unredacted.
# Same bug class already fixed in chatbot/db.py's normalize_phone().
_EASTERN_ARABIC_DIGITS = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')


def redact_pii(text: str) -> str:
    if not text:
        return text
    text = text.translate(_EASTERN_ARABIC_DIGITS)
    text = _ID_PATTERN.sub(_MASK, text)
    text = _PHONE_PATTERN.sub(_MASK, text)
    text = _EMAIL_PATTERN.sub(_MASK, text)
    text = _NAME_INTRO_PATTERN.sub(lambda m: f"{m.group(1)} {_MASK}", text)
    text = _NAME_INTRO_PATTERN_EN.sub(lambda m: f"{m.group(1)} {_MASK_EN}", text)
    return text
