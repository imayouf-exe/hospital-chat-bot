import random
import re
from datetime import date, timedelta
from chatbot.db import get_db, day_in_range


# Zero-width space/non-joiner/joiner, LTR/RTL marks, zero-width no-break
# space (BOM) — written as explicit \u escapes rather than literal
# characters so the invisible codepoints stay visible and auditable in the
# source itself instead of silently vanishing from view.
_INVISIBLE_CHARS = re.compile('[\u200b\u200c\u200d\u200e\u200f\ufeff]')


def _normalize(text: str) -> str:
    # Found live (2026-10-15, adversarial-input subagent review): a zero-
    # width space/joiner or an LTR/RTL mark pasted mid-word (invisible on
    # screen, easy to pick up from copy-pasted text) wasn't stripped here —
    # it survived into the SequenceMatcher/substring comparisons below and
    # could push an otherwise visually-correct answer below match threshold.
    text = _INVISIBLE_CHARS.sub('', text)
    # Collapses a pasted multi-line answer (e.g. a day name on one
    # line, trailing text on the next) down to single spaces before any
    # substring/SequenceMatcher comparison below -- an embedded newline
    # otherwise just rides along as an ordinary character.
    text = re.sub(r'\s+', ' ', text)
    for src, dst in {'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ة': 'ه', 'ى': 'ي'}.items():
        text = text.replace(src, dst)
    return text.strip()


# Keys are pre-normalized (alef variants collapsed, ة→ه). Values are exact DB Specialization strings.
_SPECIALTY_SYNONYMS: dict[str, str] = {
    'قلب':      'قلبية وصدرية',
    'قلبيه':    'قلبية وصدرية',
    'صدر':      'قلبية وصدرية',
    'صدريه':    'قلبية وصدرية',
    'عظام':     'عظام وعمود فقري',
    'عمود':     'عظام وعمود فقري',
    'فقري':     'عظام وعمود فقري',
    'مفاصل':    'عظام وعمود فقري',
    'جلد':      'جلدية وتجميل',
    'جلديه':    'جلدية وتجميل',
    'تجميل':    'جلدية وتجميل',
    'عيون':     'عيون',
    'عين':      'عيون',
    'بصر':      'عيون',
    'اطفال':    'أطفال',
    'طفل':      'أطفال',
    'اعصاب':    'أعصاب',
    'عصبيه':    'أعصاب',
    'نساء':     'نساء وتوليد',
    # 'نسا' (dropped hamza) found live (2026-10-16, dialect QA sweep) —
    # common Khaleeji/Gulf colloquial spelling; _normalize() doesn't fold
    # away a trailing hamza (ء), so this needs its own key rather than
    # relying on 'نساء' to match it.
    'نسا':      'نساء وتوليد',
    'ولاده':    'نساء وتوليد',
    'توليد':    'نساء وتوليد',
    'نسائيه':   'نساء وتوليد',
    'طوارئ':    'طوارئ وحوادث',
    'حوادث':    'طوارئ وحوادث',
    'باطني':    'باطنية',
    'داخليه':   'باطنية',
    'مسالك':    'مسالك بولية',
    'بوليه':    'مسالك بولية',
    # Found live (2026-10-16, QA sweep): this dict's own keys must already be
    # in _normalize()'d form since lookups always normalize the input first
    # — 'كلى' (alef maksura ى) never matches because _normalize() converts
    # ى→ي before every lookup, silently making this key permanently dead
    # code. 'كليه' right below was unaffected (no ى/أ/إ/آ/ة to begin with).
    'كلي':      'مسالك بولية',
    'كليه':     'مسالك بولية',
    'انف':      'أنف وأذن وحنجرة',
    'اذن':      'أنف وأذن وحنجرة',
    'حنجره':    'أنف وأذن وحنجرة',
    'نفسي':     'نفسية',
}

# Maps normalized day keyword → canonical day string used in DB Available_Days column
_DAY_MAP: dict[str, str] = {
    'الاحد':    'الأحد',   'احد':      'الأحد',
    'الاثنين':  'الاثنين', 'اثنين':    'الاثنين',
    'الثلاثاء': 'الثلاثاء','ثلاثاء':   'الثلاثاء',
    'الاربعاء': 'الأربعاء','اربعاء':   'الأربعاء',
    'الخميس':   'الخميس',  'خميس':     'الخميس',
    'الجمعه':   'الجمعة',  'جمعه':     'الجمعة',
    'السبت':    'السبت',   'سبت':      'السبت',
}

# Duplicated from booking_flow.py's own _ISO_TO_CANONICAL_DAY rather than
# imported -- booking_flow.py already imports _SPECIALTY_SYNONYMS FROM this
# module, so importing the other way back would be circular.
_ISO_TO_CANONICAL_DAY = {
    7: 'الأحد', 1: 'الاثنين', 2: 'الثلاثاء', 3: 'الأربعاء',
    4: 'الخميس', 5: 'الجمعة', 6: 'السبت',
}


def _extract_day(msg_n: str) -> str | None:
    for token in msg_n.split():
        if token in _DAY_MAP:
            return _DAY_MAP[token]
    # Found live (2026-10-20, dynamic-handler typing sweep): relative day
    # references ("اليوم"/"غداً") were never resolved here at all -- only
    # literal weekday names matched _DAY_MAP -- so "دكتور قلب اليوم" silently
    # skipped the day filter entirely instead of resolving to the real
    # current weekday, returning every doctor in that specialty regardless
    # of whether they're actually in today. Same gap booking_flow.py's
    # _has_day() already closed for 'غداً'/'اليوم' on 2026-10-15 (see its
    # own docstring) -- mirrored here independently since it can't be
    # imported (see _ISO_TO_CANONICAL_DAY's own comment above).
    if 'اليوم' in msg_n:
        return _ISO_TO_CANONICAL_DAY[date.today().isoweekday()]
    if any(w in msg_n for w in ('غد', 'بكر', 'باكر')):
        return _ISO_TO_CANONICAL_DAY[(date.today() + timedelta(days=1)).isoweekday()]
    return None


def _fmt_doctors(msg: str = '') -> str:
    conn = get_db()
    msg_n = _normalize(msg) if msg else ''

    # 1. Specialty — try synonym map first, then DB substring fallback
    matched_specialty = None
    if msg_n:
        for token in msg_n.split():
            # Found live (2026-10-20, dynamic-handler typing sweep): only the
            # bare definite article 'ال' was ever stripped before a synonym-
            # dict lookup -- the equally common preposition+article compound
            # 'بال' ("with/at the", the natural way to phrase "الدكتور
            # المختص بالاذن"/"دكتور بالقلب") was never stripped, so these
            # tokens matched neither the dict nor (for specialty names whose
            # own canonical DB text already bakes in a 'و' conjunction, e.g.
            # 'أنف وأذن وحنجرة') the DB substring fallback below -- "بالاذن"/
            # "بالقلب" silently fell through to the full unfiltered doctor
            # list instead of the one specialty actually named.
            if token.startswith('بال') and len(token) > 4:
                root = token[3:]
            elif token.startswith('ال') and len(token) > 3:
                root = token[2:]
            else:
                root = token
            if root in _SPECIALTY_SYNONYMS:
                matched_specialty = _SPECIALTY_SYNONYMS[root]
                break
            if token in _SPECIALTY_SYNONYMS:
                matched_specialty = _SPECIALTY_SYNONYMS[token]
                break
        if not matched_specialty:
            specialty_rows = conn.execute(
                "SELECT DISTINCT Specialization FROM doctor WHERE Is_Active = 1"
            ).fetchall()
            for row in specialty_rows:
                sp_n = _normalize(row['Specialization'])
                if sp_n in msg_n or any(w in msg_n for w in sp_n.split() if len(w) > 2):
                    matched_specialty = row['Specialization']
                    break

    # 2. Day mentioned in message
    matched_day = _extract_day(msg_n) if msg_n else None

    # 3. Query
    if matched_specialty:
        rows = conn.execute(
            "SELECT Doctor_Name, Specialization, Available_Days, Available_Hours, Building, Floor "
            "FROM doctor WHERE Specialization = ? AND Is_Active = 1 ORDER BY Doctor_Name",
            (matched_specialty,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT Doctor_Name, Specialization, Available_Days, Available_Hours, Building, Floor "
            "FROM doctor WHERE Is_Active = 1 ORDER BY Specialization"
        ).fetchall()

    # 4. Filter by day (only if we got results; don't drop to empty)
    day_filtered = False
    if matched_day and rows:
        filtered = [r for r in rows if day_in_range(r['Available_Days'], matched_day)]
        if filtered:
            rows = filtered
            day_filtered = True

    if not rows:
        target = matched_specialty or 'المستشفى'
        return f"لا يوجد أطباء متاحون في {target} حالياً. اتصل على: 920000000"

    # 5. Header
    if matched_specialty and day_filtered:
        header = f"أطباء {matched_specialty} المتاحون يوم {matched_day}:\n"
    elif matched_specialty:
        header = f"أطباء {matched_specialty} في مستشفى الرعاية:\n"
    elif day_filtered:
        header = f"الأطباء المتاحون يوم {matched_day}:\n"
    else:
        header = "يضم المستشفى الأطباء المتخصصين التاليين:\n"

    lines = [header]
    for d in rows:
        lines.append(
            f"• {d['Doctor_Name']} — {d['Specialization']}\n"
            f"  الأيام: {d['Available_Days']} | {d['Available_Hours']}\n"
            f"  الموقع: {d['Building']}، {d['Floor']}"
        )
    lines.append("\nللحجز: 920000000 أو تطبيق المستشفى")
    return "\n".join(lines)


def _fmt_book_appointment() -> str:
    conn = get_db()
    rows = conn.execute(
        "SELECT Doctor_Name, Specialization, Available_Days, Available_Hours "
        "FROM doctor WHERE Specialization != 'طوارئ وحوادث' AND Is_Active = 1 ORDER BY Specialization"
    ).fetchall()
    if not rows:
        return "للحجز اتصل على: 920000000"
    lines = ["يسعدنا مساعدتك في حجز موعد. الأطباء المتاحون:\n"]
    for d in rows:
        lines.append(
            f"• {d['Doctor_Name']} — {d['Specialization']}\n"
            f"  {d['Available_Days']} | {d['Available_Hours']}"
        )
    lines.append(
        "\nطرق الحجز:\n"
        "• الاتصال على: 920000000\n"
        "• تطبيق المستشفى\n"
        "• الحضور للاستقبال\n\n"
        "ما هو التخصص الذي تحتاجه؟"
    )
    return "\n".join(lines)


def _fmt_departments() -> str:
    conn = get_db()
    rows = conn.execute(
        "SELECT Department_Name, Location, Phone, Description FROM department"
    ).fetchall()
    if not rows:
        return "عذراً، لا توجد بيانات أقسام متاحة. اتصل على: 920000000"
    lines = ["أقسام المستشفى ومواقعها:\n"]
    for d in rows:
        lines.append(
            f"• {d['Department_Name']}\n"
            f"  الموقع: {d['Location']}\n"
            f"  {d['Description']} | {d['Phone']}"
        )
    return "\n".join(lines)


def _fmt_working_hours() -> str:
    conn = get_db()
    rows = conn.execute(
        "SELECT department, hours, notes FROM working_hours"
    ).fetchall()
    if not rows:
        return "عذراً، لا توجد بيانات أوقات عمل متاحة. اتصل على: 920000000"
    lines = ["أوقات عمل أقسام المستشفى:\n"]
    for r in rows:
        note = f" — {r['notes']}" if r['notes'] else ""
        lines.append(f"• {r['department']}: {r['hours']}{note}")
    return "\n".join(lines)


def _fmt_lab_results() -> str:
    conn = get_db()
    rows = conn.execute(
        "SELECT Test_Name, Description, Test_Cost FROM test ORDER BY Test_Name"
    ).fetchall()
    lines = ["الفحوصات والتحاليل المتاحة في مختبر المستشفى:\n"]
    for t in rows:
        lines.append(f"• {t['Test_Name']}: {t['Description']} — {t['Test_Cost']:.0f} ريال")
    # Found live (2026-10-20, typed-phrasing probe): "متى تجهز نتائجي"-style
    # questions are answered two different ways depending on which tier
    # happens to catch them — the FAQ table (ids 12/31) gives a specific
    # turnaround time, but the overwhelming majority of natural phrasings
    # ("متى تجهز نتائج تحليلي", "هل طلعت نتيجتي", "استفسار عن نتيجة تحليل
    # السكر", ...) score below the 0.65 FAQ threshold and fall through to
    # this Tier-2 handler instead, which never mentioned timing at all —
    # the one thing most of these questions are actually asking. Lines
    # below mirror the FAQ's own established wording so the answer is
    # consistent regardless of which tier a given phrasing happens to hit.
    lines.append(
        "\nمدة انتظار النتائج:\n"
        "• تحاليل الدم الاعتيادية: 2-4 ساعات\n"
        "• التحاليل المتخصصة: 24-48 ساعة\n"
        "• الثقافات البكتيرية: 3-5 أيام"
    )
    lines.append(
        "\nلمعرفة نتائجك الشخصية:\n"
        "• تطبيق المستشفى — تظهر النتائج فور اكتمالها\n"
        "• استقبال المختبر — المبنى B، الطابق الأرضي\n"
        # Found live (2026-10-20, _STATIC/_DYNAMIC extension sweep): this
        # line's own "داخلي 200" was invented when the turnaround-time
        # footer was added, without checking it against the already-
        # existing _STATIC['second_opinion'] entry below, which already
        # claims the exact same extension for a completely different
        # department — a real patient calling either number for the
        # wrong reason. Moved to 230, an extension nothing else in this
        # file uses.
        "• 920000000 داخلي 230"
    )
    return "\n".join(lines)


_DYNAMIC = {
    'doctor_info':      _fmt_doctors,
    'book_appointment': _fmt_book_appointment,
    'department_info':  _fmt_departments,
    'working_hours':    _fmt_working_hours,
    'lab_results':      _fmt_lab_results,
}

# Lists = random variant picked each time. Single string = always the same (factual content).
_STATIC: dict[str, str | list[str]] = {
    'check_booking': [
        "أدخل رقم جوالك وسأعرض لك حجوزاتك المسجلة.",
        "تفضل، أدخل رقم جوالك لأعرض لك مواعيدك.",
        "بكل سرور، ما رقم جوالك؟ سأبحث عن حجوزاتك.",
    ],
    'visitor_info': [
        (
            "أوقات زيارة المرضى في مستشفى الرعاية:\n"
            "• فترة الظهر: 12:00 — 2:00 مساءً\n"
            "• فترة المساء: 7:00 — 9:00 مساءً\n\n"
            "تعليمات الزيارة:\n"
            "• الحد الأقصى للزوار: شخصان في آن واحد\n"
            "• يُرجى إحضار الهوية الوطنية عند الدخول\n"
            "• الأطفال دون 12 سنة غير مسموح لهم بالدخول (عدا قسم الأطفال)\n"
            "• قسم العناية المركزة: زيارة محدودة بالمرافق المباشر فقط\n"
            "• للاستفسار: 920000000"
        ),
        (
            "مواعيد الزيارة:\n"
            "• الظهر: 12:00 — 2:00 م\n"
            "• المساء: 7:00 — 9:00 م\n\n"
            "يُسمح بزائرين كحد أقصى في آن واحد. الهوية الوطنية مطلوبة عند الدخول.\n"
            "للاستفسار: 920000000"
        ),
    ],
    'complaint': [
        (
            "نأخذ ملاحظاتك بجدية تامة. طرق تقديم الشكوى أو الاقتراح:\n\n"
            "• مكتب الشكاوى: الطابق الأول، مفتوح 8 صباحاً — 4 مساءً\n"
            "• الهاتف: 920000000 داخلي 100\n"
            "• صندوق الاقتراحات: عند مدخل كل قسم\n"
            "• تطبيق المستشفى: قسم «تواصل معنا»\n\n"
            "سيتم الرد على الشكوى خلال 3 أيام عمل.\n"
            "شكراً لمساعدتك في تحسين خدماتنا."
        ),
        (
            "رأيك يهمنا. يمكنك تقديم شكواك أو اقتراحك عبر:\n\n"
            "• مكتب الشكاوى — الطابق الأول (8 ص — 4 م)\n"
            "• الاتصال: 920000000 داخلي 100\n"
            "• تطبيق المستشفى — قسم «تواصل معنا»\n\n"
            "سنرد عليك خلال 3 أيام عمل."
        ),
    ],
    'blood_donation': (
        "بنك الدم — مستشفى الرعاية:\n\n"
        "الموقع: المبنى B، الطابق الأرضي\n"
        "أوقات العمل: 7 صباحاً — 7 مساءً (يومياً)\n"
        "الهاتف: 920000000 داخلي 300\n\n"
        "شروط التبرع:\n"
        "• العمر: 18 — 60 سنة\n"
        "• الوزن: 50 كجم فأكثر\n"
        "• الفترة بين تبرعين: 90 يوماً\n"
        "• الصحة العامة جيدة وخالٍ من الأمراض المزمنة\n\n"
        "التبرع مجاني ويستغرق حوالي 15 دقيقة."
    ),
    'wait_time': [
        (
            "أوقات الانتظار تختلف حسب القسم والوقت:\n\n"
            "• الطوارئ: فوري للحالات الحرجة\n"
            "• العيادات الخارجية: 20 — 45 دقيقة عادةً\n"
            "• المختبر: 10 — 20 دقيقة لأخذ العينة\n"
            "• الأشعة: 15 — 30 دقيقة\n\n"
            "نصيحة: الفترة الصباحية (8 — 10 ص) أقل ازدحاماً.\n"
            "لمتابعة رقم دورك: استخدم شاشات الانتظار في القسم أو اتصل على 920000000."
        ),
        (
            "متوسط أوقات الانتظار:\n\n"
            "• العيادات الخارجية: 20 — 45 دقيقة\n"
            "• المختبر: 10 — 20 دقيقة\n"
            "• الأشعة: 15 — 30 دقيقة\n\n"
            "للاطلاع على رقم دورك: شاشات الانتظار في القسم أو اتصل على 920000000."
        ),
    ],
    'home_care': (
        "خدمة الرعاية الصحية المنزلية متاحة للحالات المستقرة.\n\n"
        "الخدمات المقدمة:\n"
        "• تغيير الضمادات والجروح\n"
        "• تطبيق الحقن والمصل\n"
        "• قياس العلامات الحيوية\n"
        "• جلسات العلاج الطبيعي\n"
        "• متابعة المرضى بعد العمليات\n"
        "• رعاية كبار السن والمرضى المزمنين\n\n"
        "للحجز والاستفسار: 920000000 داخلي 450\n"
        "مواعيد الخدمة: 7 صباحاً — 10 مساءً"
    ),
    'second_opinion': (
        "خدمة الرأي الطبي الثاني متاحة في مستشفى الرعاية.\n\n"
        "كيفية الطلب:\n"
        "• احجز استشارة عبر: 920000000\n"
        "• أحضر ملفك الطبي الكامل وتقارير التشخيص\n"
        "• سيراجع المتخصص حالتك ويقدم رأيه المستقل\n\n"
        "الأقسام المتاحة لخدمة الرأي الثاني:\n"
        "القلب، الأورام، الجراحة، الأعصاب، العظام\n\n"
        "المدة: 2 — 5 أيام عمل للحصول على التقرير.\n"
        "للاستفسار: 920000000 داخلي 200"
    ),
    'human_escalation': (
        "بالتأكيد، سأقوم بتحويل طلبك إلى أحد موظفي الدعم البشري لمساعدتك بشكل أفضل.\n"
        "لو كان الأمر عاجلاً يمكنك أيضاً الاتصال مباشرة على 920000000."
    ),
    'cancel_appointment': [
        (
            "لإلغاء أو تغيير موعدك يمكنك:\n"
            "• الاتصال على: 920000000\n"
            "• إلغاء الموعد من تطبيق المستشفى\n"
            "• الحضور للاستقبال\n"
            "يُرجى الإلغاء قبل الموعد بساعتين على الأقل."
        ),
        (
            "يمكن إلغاء موعدك أو تغييره عبر:\n"
            "• الاتصال على 920000000\n"
            "• تطبيق المستشفى\n"
            "• الحضور للاستقبال مباشرةً\n"
            "يُفضل الإلغاء قبل الموعد بساعتين على الأقل."
        ),
    ],
    'prescription_info': [
        (
            "لتجديد وصفتك الطبية:\n"
            "• تواصل مع طبيبك عبر التطبيق\n"
            "• احجز موعد متابعة\n"
            "• راجع الصيدلية مباشرة للأدوية المزمنة\n"
            "الصيدلية مفتوحة 24 ساعة في الطابق الأرضي."
        ),
        (
            "للحصول على وصفة أو تجديدها:\n"
            "• تواصل مع طبيبك عبر تطبيق المستشفى\n"
            "• راجع الصيدلية مباشرة إذا كان الدواء مزمناً\n"
            "• أو احجز موعد متابعة مع طبيبك\n"
            "الصيدلية مفتوحة 24 ساعة — الطابق الأرضي."
        ),
    ],
    'insurance_info': (
        "نقبل معظم شركات التأمين الصحي المعتمدة في المملكة، منها:\n"
        "• بوبا العربية\n"
        "• ميدغلف\n"
        "• المجموعة الطبية\n"
        "• الراجحي تكافل\n"
        "• ونسا / نجم\n"
        "يرجى إحضار بطاقة التأمين عند الزيارة. للاستفسار: 920000000"
    ),
    'billing_payment': (
        "نقبل وسائل الدفع التالية:\n"
        "• مدى / فيزا / ماستركارد\n"
        "• أبل باي / STC Pay\n"
        "• نقداً\n"
        "• تأمين صحي معتمد\n"
        "لاستفسارات الفواتير تواصل مع قسم المالية: 920000001"
    ),
    'emergency': (
        "حالة طارئة — يرجى التصرف فوراً:\n"
        "• اتصل بالإسعاف: 997\n"
        "• طوارئ المستشفى: 920000000 داخلي 911\n"
        "• توجه فوراً لقسم الطوارئ — المدخل الغربي\n\n"
        "قسم الطوارئ مفتوح 24 ساعة ويعمل بدون موعد مسبق."
    ),
    'patient_records': (
        "للحصول على سجلاتك الطبية:\n"
        "• راجع مكتب السجلات الطبية — الطابق الأول\n"
        "• مواعيد المكتب: 8 صباحاً — 4 مساءً (الأحد — الخميس)\n"
        "• يلزم تقديم الهوية الوطنية\n"
        "• مدة الإصدار: 3-5 أيام عمل\n"
        "للطلب الإلكتروني: استخدم تطبيق المستشفى."
    ),
    'greeting': [
        (
            "أهلاً وسهلاً!\n"
            "أنا المساعد الذكي لمستشفى الرعاية. كيف أقدر أساعدك اليوم؟\n"
            "يمكنني مساعدتك في: حجز مواعيد، معلومات الأطباء، نتائج التحاليل، والمزيد."
        ),
        (
            "مرحباً بك في مستشفى الرعاية.\n"
            "كيف يمكنني خدمتك؟ أنا هنا للمساعدة في أي استفسار طبي أو إداري."
        ),
        (
            "أهلاً! يسعدني خدمتك.\n"
            "بماذا أقدر أساعدك اليوم؟ سواء حجز موعد، سؤال عن طبيب، أو أي استفسار آخر."
        ),
        (
            "وعليكم السلام ومرحباً بك.\n"
            "أنا المساعد الذكي للمستشفى — كيف أقدر أفيدك؟"
        ),
    ],
    'goodbye': [
        (
            "شكراً لتواصلك معنا.\n"
            "نتمنى لك الصحة والعافية.\n"
            "لا تتردد في التواصل معنا في أي وقت. مع السلامة!"
        ),
        (
            "مع السلامة!\n"
            "يسعدنا خدمتك دائماً. نتمنى لك الشفاء العاجل."
        ),
        (
            "شكراً لزيارتك.\n"
            "نتمنى أن نكون قد أفدناك. مع السلامة وإلى اللقاء."
        ),
        (
            "في أمان الله.\n"
            "إذا احتجت مساعدة في أي وقت فنحن هنا."
        ),
    ],
}


def get_response(intent: str, message: str = '') -> str:
    if intent in _DYNAMIC:
        fn = _DYNAMIC[intent]
        try:
            return fn(message) if message and intent == 'doctor_info' else fn()
        except TypeError:
            return fn()
    entry = _STATIC.get(intent)
    if entry is None:
        return "عذراً، لم أفهم طلبك. هل يمكنك توضيح ما تحتاجه؟"
    if isinstance(entry, list):
        return random.choice(entry)
    return entry
