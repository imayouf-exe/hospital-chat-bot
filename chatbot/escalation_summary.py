import json
import os

from google import genai
from google.genai import types

from chatbot import session_store
from chatbot.logging_config import get_logger

logger = get_logger("escalation_summary")

_SYSTEM_PROMPT = (
    "أنت أداة استخراج معلومات لفريق الدعم البشري في مستشفى الرعاية. لديك محادثة "
    "بين مريض والمساعد الآلي انتهت بتحويل الحالة لموظف بشري. مهمتك تلخيص "
    "المحادثة بصيغة JSON منظمة فقط لتسهيل مراجعة الموظف لها — لست طبيباً ولا "
    "تقدم أي تشخيص أو رأي طبي أو توصية علاجية مطلقاً، فقط تستخرج ما قاله "
    "المريض فعلياً وما فعله المساعد الآلي.\n\n"
    "أعد كائن JSON بالمفاتيح التالية بالضبط:\n"
    '- "complaint": ملخص قصير لسبب تواصل المريض (نص).\n'
    '- "symptoms": قائمة بأي أعراض ذكرها المريض حرفياً (قائمة نصوص، فارغة إن لم يذكر شيئاً).\n'
    '- "duration": مدة الأعراض أو المشكلة إن ذُكرت (نص أو null).\n'
    '- "severity": شدة الحالة كما وصفها المريض إن ذُكرت (نص أو null).\n'
    '- "bot_actions_taken": ما فعله المساعد الآلي خلال المحادثة (قائمة نصوص).\n'
    '- "unresolved_issues": ما تبقى دون حل ويحتاج متابعة الموظف (قائمة نصوص).\n\n'
    "لا تضف أي مفتاح آخر، ولا تكتب أي نص خارج كائن JSON."
)


def summarize_escalation(session_id: str, intent: str, message: str) -> dict:
    """Generates a structured, staff-facing summary of the conversation that
    led to a ticket — SBAR-style extraction (complaint/symptoms/duration/
    severity/what the bot already did/what's unresolved), never a diagnosis
    or recommendation. Called lazily, on staff request (POST /staff/tickets/
    <id>/summarize), never at ticket-creation time — a Gemini call here must
    never add latency to the patient's own chat turn."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    history = session_store.get_history(session_id)
    if history:
        transcript = "\n".join(f"{'المريض' if t['role'] == 'user' else 'المساعد'}: {t['text']}" for t in history)
    else:
        # No session history available (e.g. it aged out, or the ticket
        # predates this feature) — fall back to just the triggering message.
        transcript = f"المريض: {message}"

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=f"نوع الطلب: {intent}\n\nالمحادثة:\n{transcript}",
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            temperature=0,
            response_mime_type="application/json",
        ),
    )

    raw = (response.text or "").strip()
    try:
        summary = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning("escalation_summary_parse_failed", extra={"error": str(e)})
        summary = {
            "complaint": None, "symptoms": [], "duration": None, "severity": None,
            "bot_actions_taken": [], "unresolved_issues": [],
            "parse_error": "تعذر تحليل نتيجة الملخص — راجع المحادثة كاملة.",
        }
    return summary
