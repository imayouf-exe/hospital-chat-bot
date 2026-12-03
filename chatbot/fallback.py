import os
import re
import time
from difflib import SequenceMatcher
from google import genai
from google.genai import types
from chatbot.db import get_db, faq_semantic_context
from chatbot.redact import redact_pii
from chatbot.logging_config import get_logger

logger = get_logger("fallback")

_SYSTEM_BASE = """أنت مساعد ذكي لمستشفى الرعاية في الرياض، المملكة العربية السعودية.
مهمتك مساعدة المرضى والزوار بالإجابة على استفساراتهم.
أجب دائماً بنفس اللغة التي يكتب بها المريض — إذا كتب بالإنجليزية أجب بالإنجليزية، وإذا كتب بالعربية أجب بالعربية.
بغض النظر عن اللهجة التي يكتب بها المريض (خليجية، مصرية، أو أي لهجة أخرى)، أجب دائماً بالعربية الفصحى الواضحة — لا تحاكِ لهجته.
عند ذكر اسم طبيب بالإنجليزية، استخدم بالضبط التهجئة الإنجليزية المرفقة أدناه لكل طبيب — لا تخترع تهجئة مختلفة.
كن مختصراً ومفيداً ولطيفاً. لا تتجاوز 3-4 جمل في ردك.
استند دائماً إلى بيانات المستشفى المرفقة أدناه عند الإجابة — لا تخترع معلومات.
إذا وصف المريض أعراضاً صحية، اقترح عليه التخصص الأنسب من قائمة الأطباء والتخصصات المرفقة أدناه فقط — لا تشخص الحالة ولا تقترح علاجاً أو دواءً أبداً. بعد اقتراح التخصص، ادعُ المريض لكتابة "حجز موعد" لبدء الحجز.
إذا كان السؤال خارج نطاق المستشفى، اعتذر بلطف وأعد توجيه المستخدم."""


def _build_context(user_input: str = "") -> tuple[str, list]:
    conn = get_db()

    doctors = conn.execute(
        "SELECT Doctor_Name, Doctor_Name_EN, Specialization, Available_Days, Available_Hours FROM doctor WHERE Is_Active = 1"
    ).fetchall()
    doctor_lines = "\n".join(
        f"- {d['Doctor_Name']} / {d['Doctor_Name_EN']} ({d['Specialization']}): {d['Available_Days']}, {d['Available_Hours']}"
        for d in doctors
    )

    departments = conn.execute(
        "SELECT Department_Name, Location, Description FROM department"
    ).fetchall()
    dept_lines = "\n".join(
        f"- {d['Department_Name']}: {d['Location']} — {d['Description']}"
        for d in departments
    )

    hours = conn.execute(
        "SELECT department, hours, notes FROM working_hours"
    ).fetchall()
    hours_lines = "\n".join(
        f"- {r['department']}: {r['hours']}" + (f" ({r['notes']})" if r['notes'] else "")
        for r in hours
    )

    # Added 2026-10-29 (RAG improvement pass): Tier 3 previously had zero
    # visibility into the 52-entry FAQ table -- a phrasing that missed Tier
    # 1's lexical threshold reached Gemini with no FAQ grounding at all,
    # even for ordinary policy/cost/hours questions this hospital already
    # has a correct written answer for. Retrieves via the same embedding
    # model faq_embedding_near_misses() uses for log-only near-miss
    # detection, but this is a different use case -- see
    # chatbot/db.py:faq_semantic_context()'s own module-level note for why
    # that's an acceptably different risk profile. Explicitly told to
    # ignore entries that don't actually answer the question, since a
    # retrieved-but-irrelevant entry is still "attached hospital data" the
    # system prompt instructs Gemini to rely on.
    faq_lines = ""
    if user_input:
        faq_matches = faq_semantic_context(user_input)
        if faq_matches:
            faq_lines = (
                "\n\n## أسئلة شائعة ذات صلة محتملة (استخدمها فقط إن كانت تجيب فعلاً على سؤال المريض، وتجاهلها إن لم تكن ذات صلة حقيقية):\n"
                + "\n".join(f"- س: {m['question']}\n  ج: {m['answer']}" for m in faq_matches)
            )

    context_str = (
        f"\n\n## الأطباء المتاحون:\n{doctor_lines}"
        f"\n\n## أقسام المستشفى:\n{dept_lines}"
        f"\n\n## أوقات العمل:\n{hours_lines}"
        f"{faq_lines}"
    )
    return context_str, doctors


# Found live (2026-10-16, 6-agent QA sweep, agent 5): the grounding check
# only recognized the "د." abbreviation — a hallucinated name phrased as
# "الدكتور X" / "دكتور X" / "الطبيب X" / "طبيب X" (how Gemini's generated
# Arabic prose actually tends to phrase it) sailed through unblocked.
_DOCTOR_MENTION = re.compile(
    r'\b(?:د\.\s*|د\s+|الدكتور\s+|دكتور\s+|الطبيبة?\s+|طبيبة?\s+)[؀-ۿ]+\s+[؀-ۿ]+'
)
_DOCTOR_MENTION_EN = re.compile(r'\bDr\.?\s+[A-Za-z]+(?:[-\s][A-Za-z]+){1,2}\b')
_DOCTOR_PREFIX = re.compile(r'^(?:الدكتور|دكتور|الطبيبة?|طبيبة?|د\.|د(?=\s))\s*')
_ARABIC_CHAR = re.compile(r'[؀-ۿ]')
_LATIN_CHAR = re.compile(r'[A-Za-z]')


def _is_english(text: str) -> bool:
    """Found live (2026-10-16, 6-agent QA sweep, agent 5): the Tier-3
    error/unavailable messages below were hardcoded Arabic — a non-Arabic
    user got a message they couldn't read exactly when something already
    went wrong. No Arabic characters + at least one Latin letter is enough
    to flip to the English copy; anything else (including mixed/ambiguous
    input) keeps the Arabic default."""
    return not _ARABIC_CHAR.search(text) and bool(_LATIN_CHAR.search(text))


def _fuzzy_name_match(cand_n: str, real_n: str, threshold: float, token_threshold: float) -> bool:
    """Whole-string fuzzy match alone lets a hallucinated name sharing one
    real token (e.g. the surname) through — "سعد الشمري" vs. real
    "أحمد الشمري" scores 0.76, clearing a 0.75 floor. When both names are the
    real doctors' consistent 2-token shape (given name + surname), also
    require each token to independently clear a higher floor. Any other
    shape falls back to the whole-string check alone."""
    if SequenceMatcher(None, cand_n, real_n).ratio() < threshold:
        return False
    cand_tokens, real_tokens = cand_n.split(), real_n.split()
    if len(cand_tokens) == 2 and len(real_tokens) == 2:
        return (
            SequenceMatcher(None, cand_tokens[0], real_tokens[0]).ratio() >= token_threshold
            and SequenceMatcher(None, cand_tokens[1], real_tokens[1]).ratio() >= token_threshold
        )
    return True


def _is_known_doctor(candidate: str, doctors, threshold: float = 0.75, token_threshold: float = 0.85) -> bool:
    cand_n = _DOCTOR_PREFIX.sub('', candidate).strip()
    return any(
        _fuzzy_name_match(cand_n, d['Doctor_Name'].replace('د.', '').strip(), threshold, token_threshold)
        for d in doctors
    )


# Generic role descriptors that follow "دكتور"/"طبيب" without naming anyone
# ("راجع الطبيب المختص", "الطبيب المناوب اليوم") — these aren't hallucinated
# names and shouldn't trip the grounding block.
_GENERIC_DOCTOR_REFS = {'المختص', 'مختص', 'المناوب', 'مناوب', 'المعالج', 'معالج', 'المسؤول', 'مسؤول', 'المعني', 'معني'}


def _is_specialty_reference(candidate: str, doctors) -> bool:
    """"طبيب أطفال" / "دكتور نساء وتوليد" name the SPECIALTY, not a person —
    broadening _DOCTOR_MENTION to catch "طبيب"/"دكتور" phrasing (above) means
    these now match the 2-token shape too. Only block mentions that are
    actually trying to name a person."""
    cand_tokens = _DOCTOR_PREFIX.sub('', candidate).strip().split()
    if not cand_tokens:
        return False
    if cand_tokens[0] in _GENERIC_DOCTOR_REFS:
        return True
    return any(
        ((d['Specialization'] if 'Specialization' in d.keys() else None) or '').split()[:1] == cand_tokens[:1]
        for d in doctors
    )


def _is_known_doctor_en(candidate: str, doctors, threshold: float = 0.75, token_threshold: float = 0.85) -> bool:
    cand_n = candidate.replace('Dr.', '').replace('Dr', '').strip().lower()
    return any(
        _fuzzy_name_match(
            cand_n, (d['Doctor_Name_EN'] or '').replace('Dr.', '').strip().lower(), threshold, token_threshold
        )
        for d in doctors
    )


_GROUNDING_BLOCKED_AR = "عذراً، لا أملك معلومات دقيقة كافية للإجابة على هذا السؤال. يرجى التواصل مع الاستقبال على 920000000."
_GROUNDING_BLOCKED_EN = "Sorry, I don't have accurate enough information to answer that. Please contact reception at 920000000."


def _grounding_check(response_text: str, doctors) -> str:
    for mention in _DOCTOR_MENTION.findall(response_text):
        if _is_specialty_reference(mention, doctors):
            continue
        if not _is_known_doctor(mention, doctors):
            logger.warning("grounding_check_blocked", extra={"mention": mention, "lang": "ar"})
            return _GROUNDING_BLOCKED_AR
    for mention in _DOCTOR_MENTION_EN.findall(response_text):
        if not _is_known_doctor_en(mention, doctors):
            logger.warning("grounding_check_blocked", extra={"mention": mention, "lang": "en"})
            # The response itself was in English (matched _DOCTOR_MENTION_EN,
            # not the Arabic pattern above) — block message should match.
            return _GROUNDING_BLOCKED_EN
    return response_text


def _call_gemini_with_retry(
    client, model: str, contents: str, system_instruction: str,
    max_retries: int = 1, backoff_seconds: float = 1.5,
):
    last_exc = None
    config = types.GenerateContentConfig(system_instruction=system_instruction)
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as e:
            last_exc = e
            if attempt < max_retries:
                logger.warning("tier3_retry", extra={"attempt": attempt + 1, "error": str(e)})
                time.sleep(backoff_seconds)
    raise last_exc


def get_fallback_response(user_input: str, history: list[dict] | None = None) -> str:
    unavailable_msg = (
        "Sorry, the smart assistant service is currently unavailable. Please call 920000000."
        if _is_english(user_input) else
        "عذراً، خدمة المساعد الذكي غير متاحة حالياً. يرجى الاتصال على 920000000."
    )
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return unavailable_msg

    try:
        client = genai.Client(api_key=api_key)
        user_input_r = redact_pii(user_input)
        # Raw user_input (not the redacted copy) is used for FAQ similarity
        # retrieval -- it's a local embedding lookup, never sent to Gemini
        # or logged, so redaction isn't needed here; using the un-redacted
        # text gives the retrieval step the most accurate signal.
        context_str, doctors = _build_context(user_input)
        system_prompt = _SYSTEM_BASE + context_str

        if history:
            history_str = "\n".join(
                f"{'المستخدم' if t['role'] == 'user' else 'المساعد'}: {redact_pii(t['text'])}"
                for t in history[-6:]
            )
            contents = (
                f"## المحادثة السابقة:\n{history_str}\n\n"
                f"سؤال المريض: {user_input_r}"
            )
        else:
            contents = f"سؤال المريض: {user_input_r}"

        response = _call_gemini_with_retry(client, "gemini-3.6-flash", contents, system_prompt)
        usage = getattr(response, 'usage_metadata', None)
        total_tokens = getattr(usage, 'total_token_count', None) if usage else None
        logger.info("tier3_call", extra={"total_tokens": total_tokens})
        return _grounding_check(response.text.strip(), doctors)
    except Exception as e:
        logger.error("tier3_error", extra={"error": str(e)})
        if _is_english(user_input):
            return "Sorry, a connection error occurred. Please try again or call 920000000."
        return "عذراً، حدث خطأ في الاتصال. يرجى المحاولة مجدداً أو الاتصال على 920000000."
