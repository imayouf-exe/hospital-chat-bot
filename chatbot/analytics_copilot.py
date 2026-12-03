import json
import os
from datetime import datetime, timedelta, timezone

from google import genai
from google.genai import types

from chatbot.db import get_db
from chatbot.logging_config import get_logger

logger = get_logger("analytics_copilot")

# PLAN_PHASE4_FINAL.md's Arabic analytics copilot (2026-09-22). Gemini's ONLY
# job is picking one of these template ids + params, returned as JSON — it
# never generates SQL, and every id/param it returns is re-validated against
# a hard Python-side whitelist below before anything touches the database.
# The final Arabic sentence is built by us from the real query result, not
# by Gemini narrating numbers it wasn't shown — no chance of a hallucinated
# statistic reaching a staff member.
_TEMPLATES = {
    "tickets_by_status": {
        "description": "عدد التذاكر حسب الحالة خلال فترة معينة أو كل الأوقات",
        "params": {"status": "مفتوح / قيد المعالجة / مُغلق / null لكل الحالات", "days": "عدد الأيام الماضية، أو null لكل الأوقات"},
    },
    "tickets_by_intent": {
        "description": "عدد التذاكر حسب النوع",
        "params": {"intent": "complaint / second_opinion / human_escalation / medication_refill", "days": "عدد الأيام الماضية، أو null لكل الأوقات"},
    },
    "chat_volume": {
        "description": "إجمالي عدد الرسائل المسجلة خلال فترة معينة",
        "params": {"days": "عدد الأيام الماضية، أو null لكل الأوقات"},
    },
    "top_intents": {
        "description": "أكثر النوايا (intents) تكراراً في المحادثات",
        "params": {"days": "عدد الأيام الماضية، أو null لكل الأوقات", "limit": "عدد النتائج، افتراضي 5"},
    },
    "feedback_thumbs": {
        "description": "عدد تقييمات المرضى الإيجابية والسلبية",
        "params": {"days": "عدد الأيام الماضية، أو null لكل الأوقات"},
    },
    "bookings_by_status": {
        "description": "عدد الحجوزات حسب حالتها",
        "params": {"status": "قيمة حالة حجز حقيقية، أو null لكل الحالات", "days": "عدد الأيام الماضية، أو null لكل الأوقات"},
    },
    "emergency_triage_count": {
        "description": "عدد حالات فحص الأعراض التي تم تحويلها للطوارئ",
        "params": {"days": "عدد الأيام الماضية، أو null لكل الأوقات"},
    },
}

_VALID_TICKET_STATUSES = {"مفتوح", "قيد المعالجة", "مُغلق"}
_VALID_TICKET_INTENTS = {"complaint", "second_opinion", "human_escalation", "medication_refill"}

_SYSTEM_PROMPT = (
    "أنت أداة توجيه لسؤال تحليلي من موظف مستشفى. لديك قائمة قوالب استعلام "
    "ثابتة فقط — لا تكتب SQL مطلقاً ولا تخترع قالباً غير موجود في القائمة. "
    "مهمتك فقط اختيار القالب الأنسب لسؤال الموظف واستخراج قيم المعاملات منه.\n\n"
    f"القوالب المتاحة:\n{json.dumps(_TEMPLATES, ensure_ascii=False, indent=2)}\n\n"
    "أعد كائن JSON بالمفاتيح التالية فقط:\n"
    '- "template": اسم القالب من القائمة أعلاه بالضبط.\n'
    '- "params": كائن بقيم المعاملات المطلوبة لهذا القالب.\n'
    "إذا لم يتطابق السؤال مع أي قالب، أعد \"template\": null."
)


class UnmatchedQuestion(Exception):
    pass


def _cutoff(days) -> str | None:
    if not days:
        return None
    return (datetime.now(timezone.utc) - timedelta(days=int(days))).strftime("%Y-%m-%d %H:%M:%S")


def _period_label(days) -> str:
    return f"خلال آخر {int(days)} يوم" if days else "منذ البداية"


def _run_tickets_by_status(params: dict) -> str:
    status = params.get("status")
    if status is not None and status not in _VALID_TICKET_STATUSES:
        raise ValueError(f"invalid status: {status}")
    cutoff = _cutoff(params.get("days"))
    query, args = "SELECT COUNT(*) FROM tickets WHERE 1=1", []
    if status:
        query += " AND status = ?"
        args.append(status)
    if cutoff:
        query += " AND created_at >= ?"
        args.append(cutoff)
    count = get_db().execute(query, args).fetchone()[0]
    label = f' بحالة "{status}"' if status else ""
    return f"عدد التذاكر{label} {_period_label(params.get('days'))}: {count}."


def _run_tickets_by_intent(params: dict) -> str:
    intent = params.get("intent")
    if intent not in _VALID_TICKET_INTENTS:
        raise ValueError(f"invalid intent: {intent}")
    cutoff = _cutoff(params.get("days"))
    query, args = "SELECT COUNT(*) FROM tickets WHERE intent = ?", [intent]
    if cutoff:
        query += " AND created_at >= ?"
        args.append(cutoff)
    count = get_db().execute(query, args).fetchone()[0]
    return f'عدد تذاكر "{intent}" {_period_label(params.get("days"))}: {count}.'


def _run_chat_volume(params: dict) -> str:
    cutoff = _cutoff(params.get("days"))
    query, args = "SELECT COUNT(*) FROM chat_feedback WHERE 1=1", []
    if cutoff:
        query += " AND created_at >= ?"
        args.append(cutoff)
    count = get_db().execute(query, args).fetchone()[0]
    return f"إجمالي عدد الرسائل المسجلة {_period_label(params.get('days'))}: {count}."


def _run_top_intents(params: dict) -> str:
    limit = int(params.get("limit") or 5)
    limit = max(1, min(limit, 20))
    cutoff = _cutoff(params.get("days"))
    query = "SELECT intent, COUNT(*) AS c FROM chat_feedback WHERE intent IS NOT NULL"
    args = []
    if cutoff:
        query += " AND created_at >= ?"
        args.append(cutoff)
    query += " GROUP BY intent ORDER BY c DESC LIMIT ?"
    args.append(limit)
    rows = get_db().execute(query, args).fetchall()
    if not rows:
        return f"لا توجد بيانات كافية {_period_label(params.get('days'))}."
    lines = [f"{i}. {r['intent']} ({r['c']})" for i, r in enumerate(rows, 1)]
    return f"أكثر النوايا تكراراً {_period_label(params.get('days'))}:\n" + "\n".join(lines)


def _run_feedback_thumbs(params: dict) -> str:
    cutoff = _cutoff(params.get("days"))
    query = "SELECT feedback, COUNT(*) AS c FROM chat_feedback WHERE feedback IN ('up', 'down')"
    args = []
    if cutoff:
        query += " AND created_at >= ?"
        args.append(cutoff)
    query += " GROUP BY feedback"
    rows = {r["feedback"]: r["c"] for r in get_db().execute(query, args).fetchall()}
    return (
        f"تقييمات المرضى {_period_label(params.get('days'))}: "
        f"إيجابي {rows.get('up', 0)}، سلبي {rows.get('down', 0)}."
    )


def _run_bookings_by_status(params: dict) -> str:
    real_statuses = {r[0] for r in get_db().execute("SELECT DISTINCT status FROM chatbot_booking").fetchall()}
    status = params.get("status")
    if status is not None and status not in real_statuses:
        raise ValueError(f"invalid status: {status}")
    cutoff = _cutoff(params.get("days"))
    query, args = "SELECT COUNT(*) FROM chatbot_booking WHERE 1=1", []
    if status:
        query += " AND status = ?"
        args.append(status)
    if cutoff:
        query += " AND created_at >= ?"
        args.append(cutoff)
    count = get_db().execute(query, args).fetchone()[0]
    label = f' بحالة "{status}"' if status else ""
    return f"عدد الحجوزات{label} {_period_label(params.get('days'))}: {count}."


def _run_emergency_triage_count(params: dict) -> str:
    cutoff = _cutoff(params.get("days"))
    query, args = "SELECT COUNT(*) FROM triage_log WHERE red_flag_triggered = 1", []
    if cutoff:
        query += " AND created_at >= ?"
        args.append(cutoff)
    count = get_db().execute(query, args).fetchone()[0]
    return f"عدد حالات فحص الأعراض المحوّلة للطوارئ {_period_label(params.get('days'))}: {count}."


_RUNNERS = {
    "tickets_by_status": _run_tickets_by_status,
    "tickets_by_intent": _run_tickets_by_intent,
    "chat_volume": _run_chat_volume,
    "top_intents": _run_top_intents,
    "feedback_thumbs": _run_feedback_thumbs,
    "bookings_by_status": _run_bookings_by_status,
    "emergency_triage_count": _run_emergency_triage_count,
}


def ask_analytics(question: str) -> str:
    """Maps `question` to one of _TEMPLATES via Gemini (structured JSON
    output only, never SQL), re-validates the template id and every param
    against the hard whitelists above, runs the matching parameterized
    query, and returns an Arabic sentence built from the real result."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            temperature=0,
            response_mime_type="application/json",
        ),
    )

    try:
        parsed = json.loads((response.text or "").strip())
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning("analytics_copilot_parse_failed", extra={"error": str(e)})
        raise UnmatchedQuestion("لم أفهم السؤال، حاول صياغته بشكل مختلف.")

    template_id = parsed.get("template")
    params = parsed.get("params") or {}

    if template_id not in _RUNNERS:
        raise UnmatchedQuestion("عذراً، لا يمكنني الإجابة على هذا السؤال حالياً — جرّب سؤالاً عن التذاكر أو الحجوزات أو المحادثات.")

    try:
        return _RUNNERS[template_id](params)
    except (ValueError, TypeError) as e:
        logger.warning("analytics_copilot_invalid_params", extra={"template": template_id, "error": str(e)})
        raise UnmatchedQuestion("لم أتمكن من فهم تفاصيل السؤال بدقة، حاول صياغته بشكل مختلف.")
