import os

from google import genai
from google.genai import types

from chatbot.logging_config import get_logger

logger = get_logger("lab_reader")

_DISCLAIMER = (
    "هذا استعراض أولي لما هو مطبوع في التقرير فقط، وليس تشخيصاً طبياً. "
    "يرجى مراجعة طبيبك لتفسير هذه النتائج بشكل كامل."
)

_LAB_IMAGE_PROMPT = (
    "الصورة المرفقة قد تكون تقرير نتائج تحاليل مخبرية. إذا لم تكن كذلك، "
    "أجب فقط بـ: \"لا يمكنني التعرف على هذه الصورة كتقرير نتائج مخبرية.\" ولا تكتب شيئاً آخر.\n\n"
    "إذا كانت تقرير تحاليل فعلاً، اتبع ما يلي بدقة:\n"
    "1. استخرج كل قيمة مطبوعة في التقرير (اسم التحليل، القيمة، الوحدة، والمعدل الطبيعي كما هو مطبوع في التقرير فقط).\n"
    "2. اذكر فقط أي قيمة تقع خارج المعدل الطبيعي المطبوع في نفس التقرير — لا تستنتج معدلات طبيعية من معرفتك الخاصة، "
    "استند فقط لما هو مطبوع.\n"
    "3. لا تفسر سبب أي قيمة غير طبيعية، ولا تربطها بأي حالة أو مرض، ولا تقترح تشخيصاً أو علاجاً أو دواءً مطلقاً — "
    "مهمتك هي القراءة والمقارنة بالمطبوع فقط، وليست التفسير الطبي.\n"
    "4. اكتب الملخص بالعربية الفصحى الواضحة والمختصرة.\n"
    f"5. اختم ردك دائماً بالنص التالي حرفياً، دون تعديل: \"{_DISCLAIMER}\""
)


def read_lab_image(image_bytes: bytes, mime_type: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=[
            _LAB_IMAGE_PROMPT,
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(temperature=0),
    )
    return (response.text or "").strip()
