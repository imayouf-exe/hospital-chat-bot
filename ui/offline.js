// PLAN_PHASE4_FINAL.md's offline-first PWA (2026-09-22). Runs entirely in
// the page (not the service worker — sw.js only caches static assets/FAQ
// data). Three responsibilities:
//   1. Client-side emergency detection + symptom triage (deterministic,
//      ported from chatbot/pre_classifier.py's emergency patterns and
//      chatbot/triage_flow.py's taxonomy) — MUST work with zero network,
//      and a red-flag "yes" MUST hard-stop with the 997 message and never
//      be queued for later. This is the one piece that cannot degrade.
//   2. Client-side FAQ search (simpler than search_faq_ranked(), using
//      whatever /faq data sw.js last cached) for informational questions.
//   3. An IndexedDB queue for booking/refill requests made while offline —
//      NOT a full offline replica of the interactive multi-step booking
//      flow (that needs live doctor/slot availability from the server,
//      which is unavailable offline by definition) — a queued free-text
//      request that gets submitted for real the moment connectivity
//      returns, same as a patient leaving a voicemail.

const OFFLINE_DB_NAME = "raaya-offline";
const OFFLINE_DB_VERSION = 1;
const QUEUE_STORE = "pending_requests";

function openOfflineDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(OFFLINE_DB_NAME, OFFLINE_DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(QUEUE_STORE)) {
        db.createObjectStore(QUEUE_STORE, { keyPath: "id", autoIncrement: true });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function queueOfflineRequest(sessionId, text) {
  const db = await openOfflineDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(QUEUE_STORE, "readwrite");
    tx.objectStore(QUEUE_STORE).add({ session_id: sessionId, text, queued_at: new Date().toISOString() });
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function flushOfflineQueue(sendFn) {
  const db = await openOfflineDb();
  const items = await new Promise((resolve, reject) => {
    const tx = db.transaction(QUEUE_STORE, "readonly");
    const req = tx.objectStore(QUEUE_STORE).getAll();
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  let flushed = 0;
  for (const item of items) {
    try {
      await sendFn(item.text, item.session_id);
      const tx = db.transaction(QUEUE_STORE, "readwrite");
      tx.objectStore(QUEUE_STORE).delete(item.id);
      flushed++;
    } catch {
      // Still offline or the request failed — leave it queued, try again
      // on the next 'online' event rather than losing it.
      break;
    }
  }
  return flushed;
}

// ── Emergency detection (subset of chatbot/pre_classifier.py's 'emergency'
// patterns — the load-bearing ones, not every regex variant) ──────────────

const OFFLINE_EMERGENCY_PATTERNS = [
  /إسعاف/, /لا\s*يتنفس/, /ما\s*يتنفس/, /نزيف/, /غيبوبة/,
  /سكتة\s*(دماغية|قلبية)?/, /حادث\s*مرور/, /تشنج/, /فقدان\s*الوعي/,
  /(أبي|أبغى|ابغى|اتصلوا)\s*(إسعاف|مساعدة\s*عاجلة)/,
  /(عندي|أعاني\s*من|اعاني\s*من|أشعر\s*ب|اشعر\s*ب)\s*(ألم|وجع|الم)\s*(شديد|قوي|ما\s*يطاق)/,
  /(عندي|أعاني\s*من|اعاني\s*من|أشعر\s*ب|اشعر\s*ب)\s*(ضيق|صعوبة)\s*(في\s*)?(ال)?تنفس/,
  /(لا|ما)\s*(أقدر|اقدر|أستطيع|استطيع)\s*(أتنفس|اتنفس)/,
];

const OFFLINE_EMERGENCY_MESSAGE =
  "[غير متصل] حالة طارئة — يرجى التصرف فوراً:\n" +
  "• اتصل بالإسعاف: 997\n" +
  "• توجه فوراً لأقرب قسم طوارئ\n\n" +
  "لا تنتظر عودة الاتصال بالإنترنت لهذا الأمر.";

function offlineDiacriticStrip(text) {
  return text.replace(/[ً-ٟؐ-ؚۖ-ۜ۟-۪ۨ-ۭ]/g, "");
}

function looksLikeOfflineEmergency(text) {
  const normalized = offlineDiacriticStrip(text);
  return OFFLINE_EMERGENCY_PATTERNS.some((p) => p.test(normalized));
}

// ── Offline symptom triage (ported from chatbot/triage_flow.py — same
// taxonomy, same red-flag questions, same severity/duration table) ────────

const OFFLINE_TAXONOMY = {
  "الرأس": {
    "صداع": { redFlagQ: "هل هذا أسوأ صداع في حياتك، بدأ فجأة، أو مصحوب بتيبس بالرقبة أو حمى عالية أو تغيّر بمستوى الوعي؟", specialty: "أعصاب" },
    "دوخة": { redFlagQ: "هل الدوخة مصحوبة بضعف مفاجئ في جانب من الجسم أو تشوش بالكلام أو فقدان للوعي؟", specialty: "أعصاب" },
    "تشوش رؤية": { redFlagQ: "هل فقدان أو تشوش الرؤية حدث فجأة خلال الساعات الأخيرة؟", specialty: "عيون" },
    "طنين بالأذن": { redFlagQ: "هل الطنين مصحوب بدوخة شديدة مفاجئة أو فقدان سمع مفاجئ؟", specialty: "أنف وأذن وحنجرة" },
  },
  "الصدر": {
    "ألم في الصدر": { redFlagQ: "هل الألم يمتد للذراع أو الفك، أو يصاحبه تعرق أو ضيق تنفس؟", specialty: "قلبية وصدرية" },
    "ضيق تنفس": { redFlagQ: "هل الضيق مفاجئ وشديد لدرجة صعوبة الكلام أو زُرقة الشفاه؟", specialty: "قلبية وصدرية" },
    "سعال مستمر": { redFlagQ: "هل السعال مصحوب بدم أو ضيق تنفس شديد؟", specialty: "قلبية وصدرية" },
    "خفقان": { redFlagQ: "هل الخفقان مصحوب بألم صدر أو دوخة شديدة أو إغماء؟", specialty: "قلبية وصدرية" },
  },
  "البطن": {
    "ألم في البطن": { redFlagQ: "هل الألم شديد جداً ومفاجئ، أو مصحوب بتقيؤ دم أو براز أسود أو دموي؟", specialty: "باطنية" },
    "غثيان وتقيؤ": { redFlagQ: "هل التقيؤ يحتوي دماً أو يشبه لون القهوة؟", specialty: "باطنية" },
    "إسهال": { redFlagQ: "هل الإسهال مصحوب بدم أو علامات جفاف شديد كالدوخة أو قلة التبول؟", specialty: "باطنية" },
  },
  "الظهر": {
    "ألم أسفل الظهر": { redFlagQ: "هل الألم مصحوب بضعف مفاجئ بالساقين أو فقدان السيطرة على البول أو البراز؟", specialty: "عظام وعمود فقري" },
    "ألم مع خدر بالساق": { redFlagQ: "هل الخدر أو الضعف يزداد سريعاً أو يشمل الساقين معاً؟", specialty: "عظام وعمود فقري" },
    "تيبس بالظهر": { redFlagQ: "هل التيبس مصحوب بحمى شديدة أو صعوبة بالتنفس؟", specialty: "عظام وعمود فقري" },
  },
  "الأطراف": {
    "ألم بالمفاصل": { redFlagQ: "هل المفصل متورم بشدة ومحمر جداً ومصحوب بحمى؟", specialty: "عظام وعمود فقري" },
    "تورم": { redFlagQ: "هل التورم في ساق واحدة فقط مع ألم واحمرار؟", specialty: "عظام وعمود فقري" },
    "خدر أو تنميل": { redFlagQ: "هل الخدر مفاجئ ويصيب جانباً واحداً من الجسم مع صعوبة كلام أو حركة؟", specialty: "أعصاب" },
  },
  "الجلد": {
    "طفح جلدي": { redFlagQ: "هل الطفح مصحوب بصعوبة تنفس أو تورم بالوجه أو الحلق؟", specialty: "جلدية وتجميل" },
    "حكة شديدة": { redFlagQ: "هل الحكة مصحوبة بصعوبة تنفس أو تورم بالوجه؟", specialty: "جلدية وتجميل" },
    "حروق": { redFlagQ: "هل الحرق كبير المساحة أو عميق أو في الوجه أو اليدين أو منطقة حساسة؟", specialty: "جلدية وتجميل" },
  },
};

const OFFLINE_SEVERITIES = ["خفيف", "متوسط", "شديد"];
const OFFLINE_DURATIONS = ["أقل من يوم", "يوم إلى 3 أيام", "أكثر من 3 أيام"];
const OFFLINE_YES_WORDS = new Set(["نعم", "ايوه", "أيوه", "اي", "أي", "اوكي", "ok", "موافق", "اكيد", "صح", "تمام"]);
const OFFLINE_NO_WORDS = new Set(["لا", "لأ", "كلا", "مو", "ماعندي"]);

function offlineTriageLevel(severity, duration) {
  if (severity === "شديد") return "قريب";
  if (severity === "متوسط" && duration === "أكثر من 3 أيام") return "قريب";
  return "عادي";
}

function matchOfflineChoice(text, choices) {
  const t = offlineDiacriticStrip(text).trim();
  const num = t.match(/^\s*(\d)\s*$/);
  if (num) {
    const idx = parseInt(num[1], 10) - 1;
    if (idx >= 0 && idx < choices.length) return choices[idx];
  }
  for (const c of choices) {
    if (c === t || c.includes(t) || t.includes(c)) return c;
  }
  return null;
}

let offlineTriageState = null; // { state, bodyArea, symptom, severity, duration }

function numbered(list) {
  return list.map((c, i) => `  ${i + 1}. ${c}`).join("\n");
}

function startOfflineTriage() {
  offlineTriageState = { state: "await_body_area" };
  return "[غير متصل] فحص أعراض أولي (وضع عدم الاتصال) — سيتم تسجيله محلياً حتى تعود لك خدمة الإنترنت.\n\n" +
    "ما المنطقة التي تشعر فيها بالأعراض؟\n" + numbered(Object.keys(OFFLINE_TAXONOMY));
}

function stepOfflineTriage(text) {
  const s = offlineTriageState;
  const bodyAreas = Object.keys(OFFLINE_TAXONOMY);

  if (s.state === "await_body_area") {
    const area = matchOfflineChoice(text, bodyAreas);
    if (!area) return `لم أتعرف على المنطقة. اختر رقماً من القائمة:\n${numbered(bodyAreas)}`;
    s.bodyArea = area;
    s.state = "await_symptom";
    const symptoms = Object.keys(OFFLINE_TAXONOMY[area]);
    return `ما العرض الذي تشعر به؟\n${numbered(symptoms)}`;
  }

  if (s.state === "await_symptom") {
    const symptoms = Object.keys(OFFLINE_TAXONOMY[s.bodyArea]);
    const symptom = matchOfflineChoice(text, symptoms);
    if (!symptom) return `لم أتعرف على العرض. اختر رقماً من القائمة:\n${numbered(symptoms)}`;
    s.symptom = symptom;
    s.state = "await_severity";
    return `ما شدة العرض؟\n${numbered(OFFLINE_SEVERITIES)}`;
  }

  if (s.state === "await_severity") {
    const severity = matchOfflineChoice(text, OFFLINE_SEVERITIES);
    if (!severity) return `لم أفهم الإجابة. اختر رقماً من القائمة:\n${numbered(OFFLINE_SEVERITIES)}`;
    s.severity = severity;
    s.state = "await_duration";
    return `منذ متى تعاني من هذا العرض؟\n${numbered(OFFLINE_DURATIONS)}`;
  }

  if (s.state === "await_duration") {
    const duration = matchOfflineChoice(text, OFFLINE_DURATIONS);
    if (!duration) return `لم أفهم الإجابة. اختر رقماً من القائمة:\n${numbered(OFFLINE_DURATIONS)}`;
    s.duration = duration;
    s.state = "await_red_flag";
    const q = OFFLINE_TAXONOMY[s.bodyArea][s.symptom].redFlagQ;
    return `${q}\n(نعم / لا)`;
  }

  if (s.state === "await_red_flag") {
    const normalized = offlineDiacriticStrip(text).trim();
    const tokens = new Set(normalized.split(/\s+/));
    const isYes = [...tokens].some((t) => OFFLINE_YES_WORDS.has(t));
    const isNo = [...tokens].some((t) => OFFLINE_NO_WORDS.has(t));
    if (isYes) {
      offlineTriageState = null;
      return OFFLINE_EMERGENCY_MESSAGE; // hard stop — never queued, never softened
    }
    if (isNo) {
      const { specialty } = OFFLINE_TAXONOMY[s.bodyArea][s.symptom];
      const level = offlineTriageLevel(s.severity, s.duration);
      offlineTriageState = null;
      const guidance = level === "قريب" ? "ننصحك بحجز موعد قريب (خلال يوم إلى يومين)." : "يمكنك حجز موعد بالوقت المناسب لك.";
      return `[${level}] بناءً على الأعراض، ننصح بمراجعة تخصص ${specialty}.\n${guidance}\n\n` +
        "هذا فحص أولي لا يغني عن تشخيص الطبيب.\n\n" +
        "أنت غير متصل بالإنترنت — لحجز موعد، اكتب طلبك وسيتم إرساله فور عودة الاتصال.";
    }
    const q = OFFLINE_TAXONOMY[s.bodyArea][s.symptom].redFlagQ;
    return `يرجى الإجابة بـ نعم أو لا.\n${q}`;
  }

  offlineTriageState = null;
  return "حدث خطأ. حاول مرة أخرى، أو اتصل على 920000000.";
}

// ── Offline FAQ search (simpler than search_faq_ranked() — token overlap
// only, using whatever /faq data sw.js last cached) ────────────────────────

let cachedFaqData = null;

async function loadCachedFaq() {
  if (cachedFaqData) return cachedFaqData;
  try {
    const res = await fetch("/faq");
    const data = await res.json();
    cachedFaqData = data.faq || [];
  } catch {
    cachedFaqData = [];
  }
  return cachedFaqData;
}

function searchOfflineFaq(text, faqList) {
  const queryTokens = offlineDiacriticStrip(text).split(/\s+/).filter((t) => t.length > 1);
  let best = null;
  let bestScore = 0;
  for (const entry of faqList) {
    const haystack = offlineDiacriticStrip(`${entry.question} ${entry.keywords || ""}`);
    const score = queryTokens.filter((t) => haystack.includes(t)).length;
    if (score > bestScore) {
      bestScore = score;
      best = entry;
    }
  }
  return bestScore > 0 ? best : null;
}

// ── Main offline dispatcher — called by ui/app.js when navigator.onLine
// is false instead of hitting the real API. ────────────────────────────────

async function handleOfflineMessage(text, sessionId) {
  // Emergency check first, always — even mid-triage-flow, even mid-anything.
  if (looksLikeOfflineEmergency(text)) {
    offlineTriageState = null;
    return OFFLINE_EMERGENCY_MESSAGE;
  }

  if (offlineTriageState) {
    return stepOfflineTriage(text);
  }

  const normalized = offlineDiacriticStrip(text);
  if (/فحص\s*(ال)?أعراض/.test(normalized)) {
    return startOfflineTriage();
  }

  if (/حجز|موعد|تجديد|وصفة/.test(normalized)) {
    await queueOfflineRequest(sessionId, text);
    return "[غير متصل] أنت غير متصل بالإنترنت حالياً. تم حفظ طلبك محلياً وسيتم إرساله تلقائياً فور عودة الاتصال.";
  }

  const faqList = await loadCachedFaq();
  const match = searchOfflineFaq(text, faqList);
  if (match) {
    return `[غير متصل — من الأسئلة الشائعة المحفوظة]\n${match.answer}`;
  }

  return "[غير متصل] أنت غير متصل بالإنترنت — الخدمات المتاحة حالياً محدودة (الأسئلة الشائعة المحفوظة وفحص الأعراض الأولي فقط). " +
    "سيتم استئناف الخدمة الكاملة فور عودة الاتصال.";
}
