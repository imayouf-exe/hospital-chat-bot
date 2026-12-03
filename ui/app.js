// Derived from the page's own URL, not hardcoded to 127.0.0.1 — the Flask
// API is always served from the same host as this page (same origin), so a
// hardcoded loopback address silently breaks the moment this page is loaded
// from any host other than the machine running the server itself (e.g. a
// phone on the same WiFi hitting the dev machine's LAN IP: 127.0.0.1 on the
// phone means the phone's own loopback, not the server).
const API_BASE     = `${window.location.protocol}//${window.location.hostname}:5000`;
const API_URL      = `${API_BASE}/chat`;
const VOICE_URL    = `${API_BASE}/chat/voice`;
const LAB_IMAGE_URL = `${API_BASE}/chat/lab-image`;
const FEEDBACK_URL = `${API_BASE}/feedback`;
const AUTH_URL     = `${API_BASE}/auth`;
// crypto.randomUUID() only exists in secure contexts (HTTPS or localhost) —
// loading this page via a plain-HTTP LAN IP (e.g. a phone hitting the dev
// machine's http://192.168.x.x:5000, exactly how phone testing reaches this
// server) throws here, which aborts the rest of this script's top-level
// execution and leaves every function below uninitialized. That's what
// actually caused "the booking flow shows no doctors" — the whole page was
// silently broken, not just that one flow. crypto.getRandomValues() has no
// such restriction, so build a v4-shaped id from that instead when
// randomUUID isn't available; this value is never security-sensitive.
function generateSessionId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = [...bytes].map(b => b.toString(16).padStart(2, "0"));
  return `${hex.slice(0, 4).join("")}-${hex.slice(4, 6).join("")}-${hex.slice(6, 8).join("")}-${hex.slice(8, 10).join("")}-${hex.slice(10, 16).join("")}`;
}

// sessionStorage (not localStorage) so a mid-flow reload resumes the same
// server-side flow state instead of silently orphaning it, but a booking
// flow still doesn't outlive the tab the way a device-level id would.
const SESSION_ID   = sessionStorage.getItem("sessionId") || generateSessionId();
sessionStorage.setItem("sessionId", SESSION_ID);
const MIN_DELAY    = 600;
const MAX_RECORDING_MS = 30000;
// The tier badge (فوري/FAQ/AraBERT/Gemini AI) stays always-on — it's a
// deliberate, already-Arabic-translated signal showing off the 4-tier
// pipeline. The raw intent-name+confidence line below it is not: it's
// classifier debug output (English snake_case label + a bare percentage)
// with no reason to ever reach a real patient. Gated behind ?debug=1
// instead of deleted outright, so it's still there for demos/debugging.
const DEBUG_MODE = new URLSearchParams(location.search).get("debug") === "1";

const messages      = document.getElementById("messages");
const input         = document.getElementById("userInput");
const sendBtn       = document.getElementById("sendBtn");
const micBtn        = document.getElementById("micBtn");
const labImageBtn   = document.getElementById("labImageBtn");
const labImageInput = document.getElementById("labImageInput");
const flowCancelBtn = document.getElementById("flowCancelBtn");
const accountBtn    = document.getElementById("accountBtn");
const accountDot    = document.getElementById("accountDot");
const sheetScrim    = document.getElementById("sheetScrim");
const accountSheet  = document.getElementById("accountSheet");
const sheetContent  = document.getElementById("sheetContent");

// .chat-body (the positioning context for .account-sheet/.chat-header/etc,
// wrapped inside .chat-container alongside the desktop-only .term-titlebar
// strip) is overflow:hidden and never meant to scroll itself — only its
// children (#messages, .sheet-content) scroll internally. But
// overflow:hidden still counts as a valid target for the browser's default
// focus-scroll-into-view behavior (and, observed live, some automation/
// assistive-tech interactions too), which silently sets its scrollTop and
// never resets it — every subsequent "closed" render of the account sheet
// (positioned via top:100%, relative to this element's own scrolled
// viewport) then renders shifted by that leftover offset, peeking into
// view. Rather than chase every possible trigger, enforce the invariant
// directly: this element's scroll position is always 0.
const chatBody = document.querySelector(".chat-body");
chatBody.addEventListener("scroll", () => {
  chatBody.scrollTop = 0;
  chatBody.scrollLeft = 0;
});

const TIER_LABELS = {
  0: { label: "فوري",     cls: "tier-0" },
  1: { label: "FAQ",       cls: "tier-1" },
  2: { label: "AI Model",  cls: "tier-2" },
  3: { label: "Gemini AI", cls: "tier-3" },
};

// null | 'specialty' | 'doctor' | 'day' | 'time'
let bookingFlowStep = null;
let bookingFlowData = { doctorHours: "" };
let lastDispatchData = null;

const SPECIALTIES = [
  "باطنية", "قلبية وصدرية", "عظام وعمود فقري", "نساء وتوليد",
  "أطفال", "عيون", "جلدية وتجميل", "أعصاب",
  "نفسية", "مسالك بولية", "أنف وأذن وحنجرة",
];

// ── Parsing helpers ───────────────────────────────────────────────────────────

// Returns [{name, days, hours}] from the bot's specialty-step response.
// Format per doctor line:  "  1. د. الاسم\n     الأيام: X | Y"
//
// Found live (2026-10-15 Playwright typing sweep, test case with a generic
// "ابغى احجز موعد" trigger): the 11-item specialty LIST ("  1. أطفال\n  2.
// أعصاب\n...") matches the exact same "  N. name" line shape as a real
// doctor list -- the only real difference is that a genuine doctor entry
// is always immediately followed by an "الأيام: X | Y" line and a
// specialty entry never is. Entries that never got that follow-up line
// are now dropped rather than kept with blank days/hours, so a specialty
// list correctly parses to [] instead of 11 fake "doctors" -- which used
// to make sendMessage()'s typed-trigger upgrade path (below) think a
// generic trigger had already skipped to a doctor list, mislabeling the
// specialty cards as doctor cards (wrong onclick handler, wrong
// bookingFlowStep) for the single most common booking trigger shape.
function parseDoctorsFromResponse(text) {
  const doctors = [];
  let current = null;
  for (const line of text.split("\n")) {
    const nameM = line.match(/^\s{1,6}\d+\.\s+(.+?)$/);
    if (nameM) {
      if (current && current.hours) doctors.push(current);
      current = { name: nameM[1].trim(), days: "", hours: "" };
      continue;
    }
    const infoM = line.match(/^\s+الأيام:\s*(.+?)\s*\|\s*(.+?)\s*$/);
    if (infoM && current) {
      current.days  = infoM[1].trim();
      current.hours = infoM[2].trim();
    }
  }
  if (current && current.hours) doctors.push(current);
  return doctors;
}

// Extracts available days/hours from the doctor-confirmation response.
// Format: "اخترت X.\nالأيام المتاحة: Y\nالأوقات: Z\n..."
function parseDoctorConfirmation(text) {
  const daysM  = text.match(/الأيام المتاحة:\s*(.+)/);
  const hoursM = text.match(/الأوقات:\s*(.+)/);
  return {
    days:  daysM  ? daysM[1].trim()  : "",
    hours: hoursM ? hoursM[1].trim() : "",
  };
}

const ALL_WEEKDAYS = ["الأحد", "الاثنين", "الثلاثاء", "الأربعاء", "الخميس"];

// Mirrors chatbot/db.py:day_in_range() — keep these two in sync if either changes.
const WEEKDAY_ORDER = ["الأحد", "الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت"];

function dayInRange(availableDays, day) {
  if (!availableDays) return true;
  if (availableDays.includes("جميع") || availableDays.includes("كل")) return true;
  if (availableDays.includes(day)) return true;
  for (const dash of ["—", "–", "-"]) {
    if (availableDays.includes(dash)) {
      const parts = availableDays.split(dash).map(s => s.trim());
      if (parts.length === 2 && WEEKDAY_ORDER.includes(parts[0]) && WEEKDAY_ORDER.includes(parts[1]) && WEEKDAY_ORDER.includes(day)) {
        const start = WEEKDAY_ORDER.indexOf(parts[0]), end = WEEKDAY_ORDER.indexOf(parts[1]), target = WEEKDAY_ORDER.indexOf(day);
        return start <= end ? (start <= target && target <= end) : (target >= start || target <= end);
      }
      return false;
    }
  }
  return false;
}

function parseAvailableDays(daysStr) {
  if (!daysStr) return ALL_WEEKDAYS;
  const found = WEEKDAY_ORDER.filter(d => dayInRange(daysStr, d));
  return found.length > 0 ? found : ALL_WEEKDAYS;
}

function parseArabicHour(str) {
  const m = str.trim().match(/(\d+):(\d+)\s*([صم])/);
  if (!m) return null;
  let h = parseInt(m[1]);
  if (m[3] === "م" && h !== 12) h += 12;
  if (m[3] === "ص" && h === 12) h = 0;
  return h;
}

function formatArabicTime(h) {
  const period = h >= 12 ? "م" : "ص";
  const display = h % 12 || 12;
  return `${display}:00 ${period}`;
}

// Generates one-hour slots from a range string like "8:00 ص — 2:00 م"
function parseTimeSlots(hoursStr) {
  if (!hoursStr) return [];
  if (hoursStr.includes("24 ساعة")) return ["24 ساعة"];
  const parts = hoursStr.split(/\s*[—–-]\s*/);
  if (parts.length < 2) return [hoursStr];
  const start = parseArabicHour(parts[0]);
  const end   = parseArabicHour(parts[1]);
  if (start === null || end === null) return [hoursStr];
  const slots = [];
  for (let h = start; h < end; h++) slots.push(formatArabicTime(h));
  return slots.length > 0 ? slots : [hoursStr];
}

// ── Input lock/unlock ─────────────────────────────────────────────────────────

// allowTyping=true keeps the text input/send button live during booking's
// card-driven steps (specialty/doctor/day/time) — booking_flow.py's step()
// already matches a typed name/number/digit at every one of those states
// (see CLAUDE.md's 2026-10-14 entry), but until now the DOM-disabled input
// made that capability unreachable from the chat UI, card-click only.
// Voice/lab-image/quick-chips stay locked either way — only free-text typing
// is meant to stand in for a card click here.
function lockInput(allowTyping = false) {
  // Unconditional set, not just "skip disabling when true" — a step that
  // allows typing can run right after one that didn't (e.g. the consent
  // gate's applyActiveFlow() call fires before bookingFlowStep is set, so
  // it still locks fully; the booking-flow code immediately after it needs
  // its own lockInput(true) to actively re-open the input, not just leave
  // it as that earlier call left it).
  input.disabled = !allowTyping;
  sendBtn.disabled = !allowTyping;
  micBtn.disabled = true;
  labImageBtn.disabled = true;
  document.querySelectorAll(".quick-chip").forEach(c => { c.disabled = true; });
  flowCancelBtn.style.display = "inline-block";
}

function unlockInput() {
  input.disabled = false;
  sendBtn.disabled = false;
  micBtn.disabled = false;
  labImageBtn.disabled = false;
  document.querySelectorAll(".quick-chip").forEach(c => { c.disabled = false; });
  flowCancelBtn.style.display = "none";
  input.focus();
}

// Mirrors the server's per-turn active_flow field (booking/lookup/refill/
// triage/null) into sessionStorage so a page reload mid-flow can restore
// the lock immediately, before the first new /chat response even comes
// back — flow_state persists server-side across reloads (and SESSION_ID
// persists via sessionStorage), so without this a reloaded page starts
// fully unlocked and the user's next message silently gets swallowed by
// whichever flow the server still thinks is active. Booking's own
// per-step logic (bookingFlowStep) still separately calls lockInput()/
// unlockInput() for its card-routing needs — those calls run after this
// one (dispatch() calls applyActiveFlow() before its own step-specific
// logic), so a step handler's explicit unlockInput() (e.g. onTimeSelect's
// free-text phone step, still "active" server-side) correctly wins.
function applyActiveFlow(activeFlow) {
  if (activeFlow) {
    sessionStorage.setItem("activeFlow", activeFlow);
    // Booking's card steps accept typed free text same as a card click —
    // see lockInput()'s comment. Lookup/refill/triage still lock fully
    // here; their own free-text prompts re-open the input further down in
    // dispatch() via the "رقم جوالك" check instead.
    lockInput(activeFlow === "booking" && !!bookingFlowStep);
  } else {
    sessionStorage.removeItem("activeFlow");
    unlockInput();
  }
}

flowCancelBtn.onclick = async () => {
  appendMessage("user", "إلغاء");
  // Clear the step marker first so dispatch()'s "doctor -> auto-advance to
  // day cards" logic doesn't fire on the cancellation response text.
  bookingFlowStep = null;
  await dispatch("إلغاء");
  resetFlow();
};

function resetFlow() {
  bookingFlowStep = null;
  bookingFlowData  = { doctorHours: "" };
  input.placeholder = "اكتب رسالتك هنا...";
  invalidateAllCards();
  // Re-derive lock state from the last-known server truth (already set by
  // dispatch()'s applyActiveFlow call) instead of force-unlocking — a
  // caller of resetFlow() only knows booking ended, not whether some other
  // flow (e.g. a pre-existing triage session) is genuinely still active.
  applyActiveFlow(sessionStorage.getItem("activeFlow"));
}

// Restore the lock immediately on page load if a flow was left active —
// SESSION_ID and this mirror both persist via sessionStorage, but the
// server's real flow_state can only be confirmed by the next /chat
// response. This is a best-effort placeholder for the gap between "page
// loads" and "first response arrives": without it, a reload mid-flow
// starts fully unlocked and the user's very first message after reloading
// can still be silently swallowed by whichever flow the server thinks is
// active, before the UI has any chance to react.
//
// allowTyping=true here (not a bare lockInput()) — found live (2026-10-15,
// subagent-driven UX review): every flow this project has (booking's
// award_time/await_phone steps, lookup/refill/cancel's phone-number
// prompts) accepts a typed free-text answer at every one of its states, so
// a full lock here was a genuine catch-22: the one placeholder meant to
// protect an in-progress flow across a reload instead soft-locked the
// patient out of continuing it at all, escapable only by hitting cancel
// and losing their progress.
if (sessionStorage.getItem("activeFlow")) lockInput(true);

// ── DOM helpers ───────────────────────────────────────────────────────────────

function appendMessage(role, text, meta = null) {
  const msg = document.createElement("div");
  msg.className = `message ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  msg.appendChild(bubble);

  if (meta && role === "bot") {
    const tier = TIER_LABELS[meta.tier];
    if (tier) {
      const badge = document.createElement("span");
      badge.className = `tier-badge ${tier.cls}`;
      badge.textContent = tier.label;

      if (meta.tier === 1 && meta.matched_question) {
        badge.title = `تطابق: "${meta.matched_question}"`;
        badge.classList.add("has-tooltip");
      }

      msg.appendChild(badge);
    }

    if (DEBUG_MODE && meta.intent && meta.confidence !== null) {
      const wrap = document.createElement("div");
      wrap.className = "confidence-bar-wrap";

      const lbl = document.createElement("div");
      lbl.className = "confidence-label";
      lbl.textContent = `${meta.intent} — ${(meta.confidence * 100).toFixed(1)}%`;

      const bar  = document.createElement("div");
      bar.className = "confidence-bar";
      const fill = document.createElement("div");
      fill.className = "confidence-fill";
      fill.style.width = `${(meta.confidence * 100).toFixed(1)}%`;

      bar.appendChild(fill);
      wrap.appendChild(lbl);
      wrap.appendChild(bar);
      msg.appendChild(wrap);
    }
  }

  messages.appendChild(msg);
  messages.scrollTop = messages.scrollHeight;
  return msg;
}

// Bumped every time a grid is superseded (a newer grid appears, or the
// flow is reset/cancelled) — each card's onclick captures the generation
// it was created under and no-ops if that generation is no longer
// current. Without this, an abandoned or superseded grid (e.g. the
// specialty cards still sitting in the chat history after the flow was
// cancelled, or after a later step's grid already replaced it) stays
// fully clickable forever: clicking it re-dispatches stale text through
// whatever the server happens to be doing now (often nothing matching),
// while the client-side handler still unconditionally advances
// bookingFlowStep as if a real continuation had happened — desyncing
// client state from the server and silently breaking every quick-chip
// for the rest of the session (confirmed live: no error, no network
// call, just nothing happens on any subsequent click).
let cardGeneration = 0;

function invalidateAllCards() {
  cardGeneration++;
  document.querySelectorAll(".card-grid .card-option:not(:disabled)")
    .forEach(c => { c.disabled = true; });
}

function appendCardGrid(items, onSelect) {
  invalidateAllCards();
  const myGeneration = cardGeneration;

  const msg = document.createElement("div");
  msg.className = "message bot";

  const grid = document.createElement("div");
  grid.className = "card-grid";
  grid.setAttribute("role", "group");
  grid.setAttribute("aria-label", "خيارات للاختيار من بينها");

  items.forEach(item => {
    const card = document.createElement("button");
    card.className = "card-option";
    card.textContent = item;
    card.onclick = () => {
      if (myGeneration !== cardGeneration) return;
      grid.querySelectorAll(".card-option").forEach(c => {
        c.disabled = true;
        c.classList.remove("selected");
      });
      card.classList.add("selected");
      onSelect(item);
    };
    grid.appendChild(card);
  });

  msg.appendChild(grid);
  messages.appendChild(msg);
  messages.scrollTop = messages.scrollHeight;
}

function appendBookingSummaryCard(booking) {
  const msg = document.createElement("div");
  msg.className = "message bot";

  const card = document.createElement("div");
  card.className = "booking-summary-card";

  const header = document.createElement("div");
  header.className = "booking-summary-header";
  header.textContent = `رقم الطلب #${booking.booking_code}`;
  card.appendChild(header);

  const rows = [
    ["الطبيب", booking.doctor_name],
    ["التخصص", booking.specialty],
    ["اليوم", `${booking.day_label} (${booking.date_label})`],
    ["الوقت", booking.time_label],
    ["الجوال", booking.phone],
  ];
  rows.forEach(([label, value]) => {
    const row = document.createElement("div");
    row.className = "booking-summary-row";
    const l = document.createElement("span");
    l.className = "booking-summary-label";
    l.textContent = label;
    const v = document.createElement("span");
    v.className = "booking-summary-value";
    v.textContent = value;
    row.appendChild(l);
    row.appendChild(v);
    card.appendChild(row);
  });

  msg.appendChild(card);
  messages.appendChild(msg);
  messages.scrollTop = messages.scrollHeight;
}

function showTyping() {
  const el = document.createElement("div");
  el.className = "message bot typing";
  el.id = "typing";
  el.innerHTML =
    '<div class="bubble" role="status" aria-label="جاري الكتابة">' +
    '<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>' +
    '</div>';
  messages.appendChild(el);
  messages.scrollTop = messages.scrollHeight;
}

function removeTyping() {
  const el = document.getElementById("typing");
  if (el) el.remove();
}

function getLastBotText() {
  const bubbles = messages.querySelectorAll(".message.bot:not(.typing) .bubble");
  return bubbles.length ? bubbles[bubbles.length - 1].textContent : "";
}

// ── Core fetch ────────────────────────────────────────────────────────────────

function logFeedback(userText, data) {
  fetch(FEEDBACK_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({
      session_id:   SESSION_ID,
      user_message: userText,
      bot_reply:    data.response,
      meta: {
        tier:       data.tier,
        intent:     data.intent,
        confidence: data.confidence,
        sources:    data.tier === 0 ? ["fast-path"] : data.tier === 1 ? ["faq"] : data.tier === 2 ? ["model"] : ["gemini"],
      },
    }),
  }).catch(() => {});
}

async function dispatch(text) {
  if (!navigator.onLine) {
    showTyping();
    const [response] = await Promise.all([
      handleOfflineMessage(text, SESSION_ID),
      new Promise(resolve => setTimeout(resolve, MIN_DELAY)),
    ]);
    removeTyping();
    lastDispatchData = { tier: null, intent: null, response };
    appendMessage("bot", response);
    return true;
  }

  showTyping();
  try {
    const [res] = await Promise.all([
      fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ message: text, session_id: SESSION_ID }),
      }),
      new Promise(resolve => setTimeout(resolve, MIN_DELAY)),
    ]);

    const data = await res.json();
    removeTyping();
    lastDispatchData = data;

    if (!res.ok) {
      appendMessage("bot", data.error || "عذراً، حدث خطأ غير متوقع. حاول مرة أخرى.");
      resetFlow();
      return false;
    }

    const meta = {
      tier:             data.tier,
      intent:           data.intent,
      confidence:       data.confidence,
      matched_question: data.matched_question,
    };
    appendMessage("bot", data.response, meta);
    logFeedback(text, data);
    if (data.booking) appendBookingSummaryCard(data.booking);

    // PDPL consent gate — buttons so a patient doesn't have to type the
    // exact word "أوافق"/"لا أوافق" by hand. Reuses the same card-grid
    // machinery as every other flow's choice step; a click just types the
    // label through quickSend(), the exact same path as typing it manually
    // — typing the words directly still works too, this is purely additive.
    if (data.awaiting_consent) {
      appendCardGrid(["أوافق", "لا أوافق"], (choice) => quickSend(choice));
    }

    // Generic lock/cancel-button handling for ANY server-side flow (lookup,
    // refill, triage — not just booking, which also drives its own extra
    // per-step UI below via bookingFlowStep). Without this, only the
    // booking flow ever showed a lock or a cancel button; a lingering
    // lookup/refill/triage session (flow_state persists server-side, and
    // SESSION_ID persists across reloads via sessionStorage) could silently
    // swallow the next unrelated message with zero visible explanation.
    applyActiveFlow(data.active_flow);

    // applyActiveFlow() above locks input for ANY active flow, but some
    // flow steps (lookup, refill, booking's post-time step) need the user
    // to type a free-text reply right away — e.g. "أدخل رقم جوالك" — not
    // pick a card. Every such prompt across the backend shares the phrase
    // "رقم جوالك" (see booking_flow.py, refill_flow.py, handlers.py), so
    // detect it here and re-open the input instead of leaving it locked
    // with no way to answer. Booking's own card-driven steps never show
    // this phrase mid-flow, so bookingFlowStep is unaffected.
    if (!bookingFlowStep && data.active_flow && data.response && data.response.includes("رقم جوالك")) {
      unlockInput();
      input.placeholder = "أدخل رقم جوالك...";
    }

    // When doctor was entered as free text, auto-advance to day cards —
    // but only on an actual match. "الأوقات:" only appears in the real
    // "اخترت <doctor>" confirmation, never in the "لم أتعرف على الطبيب"
    // re-prompt, so an empty `hours` here means the typed doctor wasn't
    // recognized and the server is still waiting on this same step.
    if (bookingFlowStep === "doctor") {
      const { days, hours } = parseDoctorConfirmation(getLastBotText());
      if (hours) {
        bookingFlowData.doctorHours = hours;
        const dayCards = parseAvailableDays(days);
        bookingFlowStep = "day";
        lockInput(true);
        appendCardGrid(dayCards, onDaySelect);
      }
    }

    return true;
  } catch {
    removeTyping();
    appendMessage("bot", "عذراً، تعذر الاتصال بالخادم. تأكد من تشغيل Flask API.");
    if (bookingFlowStep || sessionStorage.getItem("activeFlow")) {
      // Best-effort: server-side session may have advanced even though this
      // response was lost — tell it to cancel so the next message isn't fed
      // into a stale flow state the client no longer thinks is active.
      fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: "إلغاء", session_id: SESSION_ID }),
      }).catch(() => {});
    }
    // Force-unlock here rather than resetFlow()'s usual "re-derive from
    // last-known server state" — a network failure must always leave the
    // user able to retry, never stuck locked with no way to reach the
    // server that would tell it otherwise.
    bookingFlowStep = null;
    bookingFlowData  = { doctorHours: "" };
    input.placeholder = "اكتب رسالتك هنا...";
    applyActiveFlow(null);
    return false;
  }
}

// ── User-input send ───────────────────────────────────────────────────────────

// Booking's card steps dispatch through the same per-step handler a card's
// onclick already uses, whether the answer arrived by typing or by click —
// each handler parses the bot's reply, advances bookingFlowStep, and
// renders the next card grid; the generic path below doesn't know how to
// do any of that.
const BOOKING_STEP_HANDLERS = {
  specialty: onSpecialtySelect,
  doctor:    onDoctorSelect,
  day:       onDaySelect,
  time:      onTimeSelect,
};

// Shared by sendMessage() (typing a booking trigger directly, e.g. "حجز
// موعد" or "ابغى احجز عند دكتور قلب") and quickSend() (the consent gate's
// "أوافق" button replaying a pending trigger message once consent is
// granted — chatbot/pipeline.py's consent_flow.step() returns a
// replay_message that re-runs the ORIGINAL message through the normal
// chat() pipeline, which can start booking_flow exactly the same way a
// typed trigger does). Found live (2026-10-20): quickSend() never ran this
// upgrade at all — a consent-replayed trigger's reply rendered as plain
// text, applyActiveFlow("booking") locked the input with no typing
// allowed, and no card grid ever appeared — a real dead end, not just a
// missing shortcut, since nothing left afterward could unlock it. Returns
// true if it handled the response (caller should stop here), false if the
// response wasn't actually a booking-flow start (caller continues as
// normal chat).
function maybeUpgradeToBookingCards(hadActiveFlowBefore) {
  // Found live (2026-10-15, subagent-driven UX review): a completed
  // symptom-triage flow (فحص الأعراض) that hands off into booking_flow
  // with a pre-filled specialty (pipeline.py's triage interception block)
  // reports intent:"symptom_triage", not "book_appointment", for that one
  // handoff turn — triage_flow pops its own session once it hands off, so
  // every turn AFTER this one goes through the normal "Active booking
  // flow" interception and correctly reports "book_appointment"; only this
  // exact turn needs the extra check.
  const isTriageHandoff = lastDispatchData?.intent === "symptom_triage" && lastDispatchData?.active_flow === "booking";
  // hadActiveFlowBefore guards against a reload-resumed continuation of an
  // *existing* booking (e.g. typing the actual doctor name right after
  // restoring a page reloaded mid-flow) being mistaken for a fresh trigger
  // — the response in that case is whatever this step's own reply happens
  // to be (a day prompt, a rejection, ...), not a specialty/doctor list, so
  // blindly parsing and rendering it as one would show the wrong card grid
  // entirely. Without a prior activeFlow, this message is genuinely what
  // started the booking (or triage-handoff) this turn.
  if (!bookingFlowStep && !hadActiveFlowBefore && lastDispatchData?.active_flow === "booking" && lastDispatchData?.tier === 0 && (lastDispatchData?.intent === "book_appointment" || isTriageHandoff)) {
    lockInput(true);
    const lastText = getLastBotText();
    // booking_flow.start() opportunistically matches a specialty (and
    // possibly a doctor, and a day/time) already named in this same
    // trigger message, and can resolve all the way to a doctor
    // confirmation in one jump — either because the trigger bundled a
    // doctor name too, or because the specialty has exactly one active
    // doctor and auto-selects it (2026-10-20). Resume at whichever real
    // stage the server landed on instead of assuming it's always a list.
    if (lastText.startsWith("اخترت ")) {
      advanceAfterDoctorResolved(lastText);
      return true;
    }
    const doctors = parseDoctorsFromResponse(lastText);
    if (doctors.length > 0) {
      bookingFlowStep = "doctor";
      appendDoctorCardGrid(doctors);
    } else {
      bookingFlowStep = "specialty";
      appendCardGrid(SPECIALTIES, onSpecialtySelect);
    }
    return true;
  }
  return false;
}

async function sendMessage() {
  const text = input.value.trim();
  if (!text) return;
  input.value = "";

  // Captured before dispatch() can change it — distinguishes "this message
  // is what's starting a booking flow" from "a booking flow was already
  // running before this message, e.g. resumed after a reload" for the
  // typed-trigger upgrade check further down, which must only treat the
  // former shape as a fresh start.
  const hadActiveFlowBefore = sessionStorage.getItem("activeFlow");

  // Found live (2026-10-15, adversarial-input subagent review): only
  // sendBtn was disabled during the in-flight await below — the text
  // input itself stayed enabled and focused, so a fast second Enter press
  // before the first request resolved re-entered sendMessage() with
  // bookingFlowStep still unchanged, firing a second concurrent request
  // for the same step. The real double-booking case this could cause is
  // already backstopped server-side (idx_booking_slot's unique index,
  // confirmed live under genuine concurrent HTTP requests — see
  // chatbot/db.py), but disabling the input too closes the gap at its
  // source instead of relying solely on that backstop; every path below
  // already sets input.disabled definitively by the time it returns
  // (lockInput()/unlockInput() inside the step handler or dispatch()), so
  // this is never left stuck disabled.
  const stepHandler = BOOKING_STEP_HANDLERS[bookingFlowStep];
  if (stepHandler) {
    sendBtn.disabled = true;
    input.disabled = true;
    micBtn.disabled = true;
    labImageBtn.disabled = true;
    await stepHandler(text);
    // Mirrors whatever lock state the handler ended up in — still typable
    // mid-flow (e.g. doctor cards up next), fully unlocked (time step done,
    // now asking for a phone number), or still locked (an unrelated flow
    // took over).
    sendBtn.disabled = input.disabled;
    micBtn.disabled = input.disabled;
    labImageBtn.disabled = input.disabled;
    if (!input.disabled) input.focus();
    return;
  }

  sendBtn.disabled = true;
  input.disabled = true;
  micBtn.disabled = true;
  labImageBtn.disabled = true;
  appendMessage("user", text);
  const ok = await dispatch(text);

  // Typed "حجز موعد" (etc.) instead of clicking the chip — upgrade to the
  // same card-based flow instead of leaving it as a plain-text exchange.
  // Found live (2026-10-15 multi-dialect typing test, test case 1): every
  // *completed* booking's final phone-number message also carries
  // tier:0/intent:"book_appointment" (booking_flow.py's active-flow
  // interception block tags it that way) with bookingFlowStep already null
  // (onTimeSelect() clears it before the phone number is even typed) — so
  // this condition used to fire again right after a successful booking,
  // re-showing the full specialty grid and re-locking the input over the
  // confirmation card. active_flow === "booking" is the one signal that
  // actually means "a session just started", not "a session just ended" —
  // _get_active_flow() in pipeline.py computes it from is_active() AFTER
  // the turn runs, so a just-completed (popped) session reports null here.
  // Found live (2026-10-15, subagent-driven UX review): a completed
  // symptom-triage flow (فحص الأعراض) that hands off into booking_flow
  // with a pre-filled specialty (pipeline.py's triage interception block)
  // reports intent:"symptom_triage", not "book_appointment", for that one
  // handoff turn — triage_flow pops its own session once it hands off, so
  // every turn AFTER this one goes through the normal "Active booking
  // flow" interception and correctly reports "book_appointment"; only this
  // exact turn needs the extra check. Without it, this upgrade never
  // fired for a triage-originated booking: no doctor-card grid ever
  // rendered and bookingFlowStep stayed null for the rest of that booking,
  // leaving every later typed answer to fall through generic dispatch()
  // with no cards and a confusing, mismatched state trail.
  if (ok && maybeUpgradeToBookingCards(hadActiveFlowBefore)) {
    return;
  }

  if (!bookingFlowStep) {
    sendBtn.disabled = false;
    input.disabled = false;
    micBtn.disabled = false;
    labImageBtn.disabled = false;
    // Resets a flow-specific placeholder left behind by e.g. onTimeSelect()
    // ("أدخل رقم جوالك...") once that flow's free-text step has been sent
    // and we're back to normal chat — otherwise it stays stuck forever.
    // Skipped when dispatch() just set that same placeholder for THIS
    // response (lookup/refill's own "أدخل رقم جوالك" prompt) — otherwise
    // this unconditional reset clobbers it before the user ever sees it.
    if (!lastDispatchData?.response?.includes("رقم جوالك")) {
      input.placeholder = "اكتب رسالتك هنا...";
    }
    input.focus();
  }
}

// ── Quick-reply chips ─────────────────────────────────────────────────────────

async function quickSend(text) {
  if (bookingFlowStep) return;
  appendMessage("user", text);
  // Captured before dispatch() can change it — same reasoning as
  // sendMessage()'s own hadActiveFlowBefore capture just above.
  const hadActiveFlowBefore = sessionStorage.getItem("activeFlow");
  const ok = await dispatch(text);
  // Found live (2026-10-20): this is also the path "أوافق" takes — the
  // consent gate replays a pending trigger message once consent is
  // granted, which can start booking_flow exactly like a typed trigger
  // does, but this never used to check for that (see
  // maybeUpgradeToBookingCards()'s own docstring for the full story).
  if (ok && maybeUpgradeToBookingCards(hadActiveFlowBefore)) {
    return;
  }
  sendBtn.disabled = false;
  input.focus();
}

// ── Booking card flow ─────────────────────────────────────────────────────────

async function startBookingFlow() {
  if (bookingFlowStep) return;
  lockInput(true);
  bookingFlowStep = "specialty";
  appendMessage("user", "حجز موعد");
  const ok = await dispatch("أريد حجز موعد");
  // Something other than the real booking flow intercepted this message
  // (e.g. a first-time session hitting the consent gate) — its reply is
  // already rendered by dispatch(), but there's no server-side booking
  // session to build cards on top of. Fall back to plain chat instead of
  // locking the UI into a flow state the backend never actually entered.
  if (!ok || lastDispatchData?.intent !== "book_appointment") {
    resetFlow();
    return;
  }
  appendCardGrid(SPECIALTIES, onSpecialtySelect);
}

// Shared by onSpecialtySelect() below and sendMessage()'s typed-trigger
// upgrade path — both need to render a doctor-card grid from a parsed
// doctor list the same way, storing each doctor's hours for the day step.
function appendDoctorCardGrid(doctors) {
  appendCardGrid(doctors.map(d => d.name), async (name) => {
    const doc = doctors.find(d => d.name === name) || {};
    bookingFlowData.doctorHours = doc.hours || "";
    await onDoctorSelect(name);
  });
}

// Shared by onSpecialtySelect() (a specialty with exactly one active doctor
// auto-selects server-side instead of making the patient pick from a
// one-item list — booking_flow.py, 2026-10-20 — and a specialty message
// that also bundles a doctor name resolves the same way) and onDoctorSelect()
// (a doctor message that also bundles a day/time can resolve the server all
// the way past the day/time steps in one jump — booking_flow.py's
// _advance_past_doctor_choice). Either way the server's reply is one of
// _advance_past_doctor_choice()'s "اخترت <doctor>." shapes, not a doctor
// list — this resumes the client at whichever real stage the server
// actually landed on instead of assuming it's always the very next one.
function advanceAfterDoctorResolved(lastText) {
  if (lastText.includes("رقم جوالك")) {
    // Day and time were both already bundled in — booking flow is done
    // with cards entirely, just needs the phone number.
    bookingFlowStep = null;
    unlockInput();
    input.placeholder = "أدخل رقم جوالك...";
    return;
  }
  if (lastText.includes("الوقت المناسب")) {
    // A day was bundled in (and accepted) but no time came with it —
    // doctorHours wasn't captured via a day-card click this time, so pull
    // it from this same confirmation text instead.
    const { hours } = parseDoctorConfirmation(lastText);
    bookingFlowData.doctorHours = hours;
    bookingFlowStep = "time";
    const slots = parseTimeSlots(hours);
    appendCardGrid(slots.length > 0 ? slots : ["8:00 ص", "10:00 ص", "12:00 م", "2:00 م"], onTimeSelect);
    return;
  }
  if (lastText.includes("غير متاح يوم")) {
    // A day was bundled in but this doctor doesn't work it — still
    // awaiting a real day answer. Extract the days out of this rejection's
    // own "...الأيام المتاحة: X. اختر يوماً آخر." tail (parseDoctorConfirmation's
    // regex would otherwise also swallow the trailing sentence).
    const daysM = lastText.match(/الأيام المتاحة:\s*(.+?)\.\s*اختر يوماً آخر/);
    bookingFlowStep = "day";
    lockInput(true);
    appendCardGrid(parseAvailableDays(daysM ? daysM[1].trim() : ""), onDaySelect);
    return;
  }
  // No day/time bundled at all — normal "اخترت X.\nالأيام المتاحة...\n
  // الأوقات...\n\nما اليوم المفضل لديك؟" shape; show day cards same as the
  // doctor-card click path does.
  const { days, hours } = parseDoctorConfirmation(lastText);
  bookingFlowData.doctorHours = hours;
  bookingFlowStep = "day";
  lockInput(true);
  appendCardGrid(parseAvailableDays(days), onDaySelect);
}

async function onSpecialtySelect(specialty) {
  appendMessage("user", specialty);
  const ok = await dispatch(specialty);
  if (!ok) return;

  const lastText = getLastBotText();
  const doctors = parseDoctorsFromResponse(lastText);

  if (doctors.length > 0) {
    bookingFlowStep = "doctor";
    // Input stays live for typing too (applyActiveFlow already re-enabled
    // it above since bookingFlowStep is truthy).
    appendDoctorCardGrid(doctors);
  } else if (lastText.startsWith("لم أتعرف على التخصص")) {
    // Only reachable by typing (a card always sends an exact, valid
    // specialty) — server re-prompted with the same list, still awaiting
    // a specialty. Stay on this step instead of pretending we moved on.
    bookingFlowStep = "specialty";
  } else if (lastText.includes("لا يوجد أطباء متاحون")) {
    // A real specialty with zero active doctors — the flow already ended
    // server-side (is_done). Asking the user to "type a doctor" here would
    // be answering a question the server isn't asking anymore.
    resetFlow();
  } else if (lastText.startsWith("اخترت ")) {
    // The doctor is already resolved — either a single-doctor specialty
    // auto-selected, or the specialty message itself bundled a doctor name
    // (and possibly a day/time too). Not a doctor-list shape at all.
    advanceAfterDoctorResolved(lastText);
  } else {
    // Unexpected shape (e.g. a parsing miss on a genuinely valid doctor
    // list) — session is still really in await_doctor; let the user type.
    bookingFlowStep = "doctor";
    unlockInput();
    input.placeholder = "اكتب رقم الطبيب أو اسمه...";
  }
}

async function onDoctorSelect(doctorName) {
  appendMessage("user", doctorName);
  // dispatch auto-advances: 'doctor' → parses confirmation → 'day' + day
  // cards, via the generic bookingFlowStep === "doctor" block inside
  // dispatch() — but only for the "no day given yet" shape (it looks for
  // "الأوقات:"). A doctor message that also bundles a day/time can resolve
  // the server further than that in one jump (_advance_past_doctor_choice),
  // which leaves bookingFlowStep still "doctor" here — resume at whichever
  // real stage the server landed on instead of leaving the client stuck.
  await dispatch(doctorName);
  if (bookingFlowStep === "doctor") {
    advanceAfterDoctorResolved(getLastBotText());
  }
}

async function onDaySelect(day) {
  appendMessage("user", day);
  bookingFlowStep = "time"; // prevent dispatch from auto-advancing (only 'doctor' triggers it)
  const ok = await dispatch(day);
  if (!ok) return;

  const lastText = getLastBotText();
  if (lastText.startsWith("لم أفهم اليوم") || lastText.includes("غير متاح يوم")) {
    // Only reachable by typing (day cards are pre-filtered to the doctor's
    // real availability) — day wasn't understood or isn't available;
    // server re-prompted, still awaiting a day. Undo the optimistic step
    // bump above instead of showing time cards for a day that was rejected.
    bookingFlowStep = "day";
    return;
  }

  // Found live (2026-10-20): a day answer that ALSO bundles a time ("الاحد
  // الساعة ١١") skips straight to the phone prompt server-side (see
  // booking_flow.py's await_day combined day+time extraction) — this
  // handler used to unconditionally render a time-card grid afterward
  // regardless, showing a stale time-card step for a step the server had
  // already finished.
  if (lastText.includes("رقم جوالك")) {
    bookingFlowStep = null;
    unlockInput();
    input.placeholder = "أدخل رقم جوالك...";
    return;
  }

  const slots = parseTimeSlots(bookingFlowData.doctorHours);
  appendCardGrid(slots.length > 0 ? slots : ["8:00 ص", "10:00 ص", "12:00 م", "2:00 م"], onTimeSelect);
}

async function onTimeSelect(time) {
  appendMessage("user", time);
  bookingFlowStep = null;
  await dispatch(time);
  // Available → bot asks for phone; unavailable → bot shows alternatives and ends flow
  const lastText = getLastBotText();
  input.placeholder = lastText.includes("رقم جوالك")
    ? "أدخل رقم جوالك..."
    : "اكتب رسالتك هنا...";
  unlockInput();
}

// ── Voice input ───────────────────────────────────────────────────────────

let mediaRecorder = null;
let audioChunks = [];
let isRecording = false;
let recordingTimeout = null;

function pickMimeType() {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/aac"];
  for (const type of candidates) {
    if (window.MediaRecorder?.isTypeSupported?.(type)) return type;
  }
  return ""; // let the browser pick its own default
}

async function toggleVoiceRecording() {
  if (isRecording) {
    mediaRecorder.stop();
    return;
  }
  if (bookingFlowStep) return; // keep voice input out of the card-based flow for now

  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    appendMessage("bot", "المتصفح الحالي لا يدعم الإدخال الصوتي.");
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    appendMessage("bot", "يرجى السماح بالوصول إلى الميكروفون لاستخدام الإدخال الصوتي.");
    return;
  }

  const mimeType = pickMimeType();
  mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
  audioChunks = [];

  mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) audioChunks.push(e.data); };

  mediaRecorder.onstop = async () => {
    stream.getTracks().forEach(t => t.stop());
    isRecording = false;
    micBtn.classList.remove("recording");
    clearTimeout(recordingTimeout);

    const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
    if (blob.size > 0) await sendVoiceMessage(blob);
  };

  mediaRecorder.start();
  isRecording = true;
  micBtn.classList.add("recording");

  // Hard cap so a forgotten-open mic doesn't record indefinitely
  recordingTimeout = setTimeout(() => { if (isRecording) mediaRecorder.stop(); }, MAX_RECORDING_MS);
}

async function sendVoiceMessage(blob) {
  // Found live (2026-10-16, 6-agent QA sweep, agent 3): only sendBtn was
  // disabled here — the text input stayed typable, so sendMessage() could
  // fire concurrently and race this request. Both call showTyping(), which
  // creates a DOM element with the same hardcoded id="typing" — the second
  // one silently fails to render as a distinct node, and whichever
  // removeTyping() runs first removes it out from under the other response,
  // leaving replies to interleave out of order. Mirrors sendMessage()'s own
  // input-locking fix for the same race (see its comment above).
  sendBtn.disabled = true;
  input.disabled = true;
  labImageBtn.disabled = true;
  showTyping();

  const formData = new FormData();
  formData.append("audio", blob, "recording.webm");
  formData.append("session_id", SESSION_ID);

  try {
    const [res] = await Promise.all([
      fetch(VOICE_URL, { method: "POST", headers: authHeaders(), body: formData }),
      new Promise(resolve => setTimeout(resolve, MIN_DELAY)),
    ]);
    const data = await res.json();
    removeTyping();

    if (!res.ok) {
      appendMessage("bot", data.error || "تعذر معالجة التسجيل الصوتي.");
      sendBtn.disabled = false;
      input.disabled = false;
      labImageBtn.disabled = false;
      return;
    }

    appendMessage("user", data.transcript || "…");
    const meta = {
      tier:             data.tier,
      intent:           data.intent,
      confidence:       data.confidence,
      matched_question: data.matched_question,
    };
    appendMessage("bot", data.response, meta);
    speak(data.response);
    logFeedback(data.transcript || "", data);
    if (data.booking) appendBookingSummaryCard(data.booking);
  } catch {
    removeTyping();
    appendMessage("bot", "عذراً، تعذر الاتصال بالخادم.");
  }
  sendBtn.disabled = false;
  input.disabled = false;
  labImageBtn.disabled = false;
  input.focus();
}

async function sendLabImage(file) {
  // See sendVoiceMessage()'s comment above — same race, same fix.
  labImageBtn.disabled = true;
  sendBtn.disabled = true;
  input.disabled = true;
  micBtn.disabled = true;
  appendMessage("user", "[صورة تقرير مخبري]");
  showTyping();

  const formData = new FormData();
  formData.append("image", file, file.name || "lab.jpg");
  formData.append("session_id", SESSION_ID);

  try {
    const [res] = await Promise.all([
      fetch(LAB_IMAGE_URL, { method: "POST", headers: authHeaders(), body: formData }),
      new Promise(resolve => setTimeout(resolve, MIN_DELAY)),
    ]);
    const data = await res.json();
    removeTyping();

    if (!res.ok) {
      appendMessage("bot", data.error || "تعذر تحليل الصورة.");
    } else {
      appendMessage("bot", data.response);
      speak(data.response);
    }
  } catch {
    removeTyping();
    appendMessage("bot", "عذراً، تعذر الاتصال بالخادم.");
  }
  labImageBtn.disabled = false;
  sendBtn.disabled = false;
  input.disabled = false;
  micBtn.disabled = false;
  input.focus();
}

labImageBtn.onclick = () => labImageInput.click();
labImageInput.onchange = () => {
  const file = labImageInput.files[0];
  labImageInput.value = ""; // allow re-selecting the same file next time
  if (file) sendLabImage(file);
};

// Spaced digits make speechSynthesis read each one individually ("one zero
// zero...") instead of parsing the run as a single cardinal number ("one
// hundred thousand") — phone numbers, IDs, and booking codes should always
// be spoken digit-by-digit, never as a quantity.
function spellOutLongDigitRuns(text) {
  return text.replace(/\d{4,}/g, (run) => run.split("").join(" "));
}

function speak(text) {
  if (!("speechSynthesis" in window) || !text) return;
  window.speechSynthesis.cancel(); // don't overlap with any speech already playing
  const utterance = new SpeechSynthesisUtterance(spellOutLongDigitRuns(text));
  utterance.lang = "ar-SA";
  // Prefer a cloud/network Arabic voice over a local/compact one — local
  // voices are what actually sound "rough"/robotic; browsers that offer both
  // report the network ones with localService === false.
  const arabicVoices = window.speechSynthesis.getVoices().filter(v => v.lang.startsWith("ar"));
  const arabicVoice = arabicVoices.find(v => v.localService === false) || arabicVoices[0];
  if (arabicVoice) utterance.voice = arabicVoice;
  window.speechSynthesis.speak(utterance);
}

micBtn.onclick = toggleVoiceRecording;

// ── Account / auth / history sheet ──────────────────────────────────────────

let authToken     = localStorage.getItem("authToken") || null;
let authPatientId = localStorage.getItem("authPatientId") || null;
let authName      = localStorage.getItem("authName") || null;

let sheetView      = authToken ? "account" : "login"; // login | register | account | history | detail | timeline
let historyList     = null; // cached list from GET /auth/me/history
let historyDetail   = null; // cached {session_id, turns} from GET /auth/me/history/<id>
let timelineEvents  = null; // cached list from GET /auth/me/timeline

function authHeaders() {
  return authToken ? { "Authorization": `Bearer ${authToken}` } : {};
}

function setAuth(token, patientId, name) {
  authToken = token;
  authPatientId = patientId;
  authName = name;
  localStorage.setItem("authToken", token);
  localStorage.setItem("authPatientId", patientId);
  localStorage.setItem("authName", name || "");
  accountDot.hidden = false;
}

function clearAuth() {
  authToken = null;
  authPatientId = null;
  authName = null;
  localStorage.removeItem("authToken");
  localStorage.removeItem("authPatientId");
  localStorage.removeItem("authName");
  accountDot.hidden = true;
  historyList = null;
  historyDetail = null;
}

if (authToken) accountDot.hidden = false;

let sheetTriggerEl = null;

// Recomputed on every Tab press rather than cached once — renderSheet()
// rebuilds sheetContent's DOM on every view change (login -> account ->
// history -> detail), so the first/last focusable element keeps changing
// while the sheet stays open.
function getFocusableInSheet() {
  return Array.from(
    accountSheet.querySelectorAll('button, a[href], input, select, textarea, [tabindex]:not([tabindex="-1"])')
  ).filter(el => !el.disabled && el.offsetParent !== null);
}

function trapSheetFocus(e) {
  if (e.key === "Escape") {
    closeSheet();
    return;
  }
  if (e.key !== "Tab") return;
  const focusable = getFocusableInSheet();
  if (focusable.length === 0) return;
  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (e.shiftKey && document.activeElement === first) {
    e.preventDefault();
    last.focus({ preventScroll: true });
  } else if (!e.shiftKey && document.activeElement === last) {
    e.preventDefault();
    first.focus({ preventScroll: true });
  }
}

function openSheet(view) {
  sheetTriggerEl = document.activeElement;
  sheetView = view;
  renderSheet();
  sheetScrim.classList.add("open");
  accountSheet.classList.add("open");
  accountSheet.addEventListener("keydown", trapSheetFocus);
  const focusable = getFocusableInSheet();
  // preventScroll: true — .chat-container is overflow:hidden but is still a
  // valid scroll target for the browser's default focus-scroll-into-view
  // behavior. Without this, focusing an element inside the sheet (which,
  // pre-animation, sits outside the container's visible box) silently sets
  // chat-container.scrollTop, which never resets — every future "closed"
  // render of the sheet then renders shifted by that leftover offset,
  // peeking into view. Caught only by actually opening the sheet in a
  // real browser, not by any CSS/DOM inspection.
  if (focusable.length) focusable[0].focus({ preventScroll: true });
}

function closeSheet() {
  sheetScrim.classList.remove("open");
  accountSheet.classList.remove("open");
  accountSheet.removeEventListener("keydown", trapSheetFocus);
  if (sheetTriggerEl) sheetTriggerEl.focus({ preventScroll: true });
}

accountBtn.onclick = () => openSheet(authToken ? "account" : "login");
sheetScrim.onclick = closeSheet;

function fmtDateTime(sqliteUtc) {
  const d = new Date(sqliteUtc.replace(" ", "T") + "Z");
  return d.toLocaleString("ar-SA", { dateStyle: "medium", timeStyle: "short" });
}

function makeBack(label, onClick) {
  const btn = document.createElement("button");
  btn.className = "sheet-back";
  btn.textContent = `→ ${label}`;
  btn.onclick = onClick;
  return btn;
}

function renderSheet() {
  sheetContent.innerHTML = "";
  if (sheetView === "login" || sheetView === "register") renderAuthForm();
  else if (sheetView === "account") renderAccountHome();
  else if (sheetView === "history") renderHistoryList();
  else if (sheetView === "detail") renderHistoryDetail();
  else if (sheetView === "timeline") renderTimeline();
  else if (sheetView === "delete-confirm") renderDeleteConfirm();
}

// ── Login / register ─────────────────────────────────────────────────────────

function renderAuthForm() {
  const tabs = document.createElement("div");
  tabs.className = "auth-tabs";

  const loginTab = document.createElement("button");
  loginTab.type = "button";
  loginTab.className = "auth-tab" + (sheetView === "login" ? " active" : "");
  loginTab.textContent = "تسجيل الدخول";
  loginTab.onclick = () => { sheetView = "login"; renderSheet(); };

  const registerTab = document.createElement("button");
  registerTab.type = "button";
  registerTab.className = "auth-tab" + (sheetView === "register" ? " active" : "");
  registerTab.textContent = "حساب جديد";
  registerTab.onclick = () => { sheetView = "register"; renderSheet(); };

  tabs.appendChild(loginTab);
  tabs.appendChild(registerTab);
  sheetContent.appendChild(tabs);

  const title = document.createElement("div");
  title.className = "sheet-title";
  title.textContent = sheetView === "login" ? "مرحباً بعودتك" : "إنشاء حساب جديد";
  sheetContent.appendChild(title);

  const sub = document.createElement("div");
  sub.className = "sheet-sub";
  sub.textContent = sheetView === "login"
    ? "سجّل الدخول لمتابعة محادثاتك السابقة"
    : "احفظ محادثاتك وتابعها لاحقاً";
  sheetContent.appendChild(sub);

  const form = document.createElement("form");

  let nameInput = null;
  if (sheetView === "register") {
    const nameField = document.createElement("div");
    nameField.className = "auth-field";
    nameField.innerHTML = '<label for="authName">الاسم</label>';
    nameInput = document.createElement("input");
    nameInput.type = "text";
    nameInput.id = "authName";
    nameInput.autocomplete = "name";
    nameField.appendChild(nameInput);
    form.appendChild(nameField);
  }

  const phoneField = document.createElement("div");
  phoneField.className = "auth-field";
  phoneField.innerHTML = '<label for="authPhone">رقم الجوال</label>';
  const phoneInput = document.createElement("input");
  phoneInput.type = "tel";
  phoneInput.id = "authPhone";
  phoneInput.autocomplete = "tel";
  phoneInput.inputMode = "numeric";
  phoneField.appendChild(phoneInput);
  form.appendChild(phoneField);

  const passField = document.createElement("div");
  passField.className = "auth-field";
  passField.innerHTML = '<label for="authPassword">كلمة المرور</label>';
  const passInput = document.createElement("input");
  passInput.type = "password";
  passInput.id = "authPassword";
  passInput.autocomplete = sheetView === "login" ? "current-password" : "new-password";
  passField.appendChild(passInput);
  form.appendChild(passField);

  const errorEl = document.createElement("div");
  errorEl.className = "auth-error";
  form.appendChild(errorEl);

  const submitBtn = document.createElement("button");
  submitBtn.type = "submit";
  submitBtn.className = "auth-submit";
  submitBtn.textContent = sheetView === "login" ? "دخول" : "إنشاء حساب";
  form.appendChild(submitBtn);

  form.onsubmit = async (e) => {
    e.preventDefault();
    errorEl.textContent = "";
    const phone = phoneInput.value.trim();
    const password = passInput.value;
    if (!phone || !password) {
      errorEl.textContent = "يرجى تعبئة جميع الحقول";
      return;
    }
    submitBtn.disabled = true;
    const endpoint = sheetView === "login" ? "/login" : "/register";
    const body = sheetView === "login"
      ? { phone, password, session_id: SESSION_ID }
      : { phone, password, name: nameInput.value.trim(), session_id: SESSION_ID };
    let res;
    try {
      res = await fetch(AUTH_URL + endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch {
      // Found live (2026-10-16, 6-agent QA sweep, agent 3): a genuine server
      // crash (5xx with an HTML error page or empty body, not JSON) made the
      // res.json() parse below throw, landing in this same catch and
      // claiming "can't connect to server" — misleading, since the request
      // reached the server fine. fetch() itself only throws on an actual
      // network failure, so this catch is now scoped to just that call.
      errorEl.textContent = "تعذر الاتصال بالخادم.";
      submitBtn.disabled = false;
      return;
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      errorEl.textContent = data.error || `حدث خطأ في الخادم (${res.status}). حاول مرة أخرى.`;
      submitBtn.disabled = false;
      return;
    }
    setAuth(data.token, data.patient_id, data.name);
    sheetView = "account";
    renderSheet();
  };

  sheetContent.appendChild(form);
}

// ── Logged-in home ───────────────────────────────────────────────────────────

function renderAccountHome() {
  const row = document.createElement("div");
  row.className = "account-row";

  const avatar = document.createElement("div");
  avatar.className = "account-avatar";
  avatar.textContent = (authName || "?").trim().charAt(0);

  const name = document.createElement("div");
  name.className = "account-name";
  name.textContent = authName || "مستخدم";

  row.appendChild(avatar);
  row.appendChild(name);
  sheetContent.appendChild(row);

  const historyBtn = document.createElement("button");
  historyBtn.className = "account-menu-btn";
  historyBtn.innerHTML = '<span>المحادثات السابقة</span><span class="chevron">‹</span>';
  historyBtn.onclick = () => { sheetView = "history"; historyList = null; renderSheet(); };
  sheetContent.appendChild(historyBtn);

  const timelineBtn = document.createElement("button");
  timelineBtn.className = "account-menu-btn";
  timelineBtn.innerHTML = '<span>سجل الأحداث</span><span class="chevron">‹</span>';
  timelineBtn.onclick = () => { sheetView = "timeline"; timelineEvents = null; renderSheet(); };
  sheetContent.appendChild(timelineBtn);

  const logoutBtn = document.createElement("button");
  logoutBtn.className = "account-menu-btn danger";
  logoutBtn.textContent = "تسجيل الخروج";
  logoutBtn.onclick = () => {
    clearAuth();
    sheetView = "login";
    renderSheet();
  };
  sheetContent.appendChild(logoutBtn);

  const deleteBtn = document.createElement("button");
  deleteBtn.className = "account-menu-btn danger";
  deleteBtn.innerHTML = '<span>حذف بياناتي</span><span class="chevron">‹</span>';
  deleteBtn.onclick = () => { sheetView = "delete-confirm"; renderSheet(); };
  sheetContent.appendChild(deleteBtn);
}

// ── Delete my data (PDPL right to erasure — DELETE /auth/me/delete) ─────────

function renderDeleteConfirm() {
  sheetContent.appendChild(makeBack("الحساب", () => { sheetView = "account"; renderSheet(); }));

  const title = document.createElement("div");
  title.className = "sheet-title";
  title.textContent = "حذف بياناتي";
  sheetContent.appendChild(title);

  const sub = document.createElement("div");
  sub.className = "sheet-sub";
  sub.textContent =
    "سيتم حذف سجل محادثاتك وحجوزاتك وطلباتك المرتبطة بهذا الحساب نهائياً، " +
    "ولن تتمكن من تسجيل الدخول بهذا الحساب بعد ذلك. سجلك الطبي الرسمي لدى " +
    "المستشفى لا يتأثر بهذا الإجراء. هذا الإجراء لا يمكن التراجع عنه.";
  sheetContent.appendChild(sub);

  const errorEl = document.createElement("div");
  errorEl.className = "auth-error";
  sheetContent.appendChild(errorEl);

  const confirmBtn = document.createElement("button");
  confirmBtn.className = "auth-submit danger";
  confirmBtn.textContent = "تأكيد الحذف نهائياً";
  confirmBtn.onclick = async () => {
    errorEl.textContent = "";
    confirmBtn.disabled = true;
    try {
      const res = await fetch(AUTH_URL + "/me/delete", {
        method: "DELETE",
        headers: authHeaders(),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        errorEl.textContent = data.error || "تعذر حذف البيانات. حاول مرة أخرى.";
        confirmBtn.disabled = false;
        return;
      }
      // Deletion also disables login (Password_Hash cleared server-side) —
      // the local token is now dead too, so log out unconditionally.
      clearAuth();
      sheetView = "login";
      renderSheet();
    } catch {
      errorEl.textContent = "تعذر الاتصال بالخادم.";
      confirmBtn.disabled = false;
    }
  };
  sheetContent.appendChild(confirmBtn);

  const cancelBtn = document.createElement("button");
  cancelBtn.type = "button";
  cancelBtn.className = "auth-submit secondary";
  cancelBtn.textContent = "إلغاء";
  cancelBtn.onclick = () => { sheetView = "account"; renderSheet(); };
  sheetContent.appendChild(cancelBtn);
}

// ── History list ──────────────────────────────────────────────────────────────

async function renderHistoryList() {
  sheetContent.appendChild(makeBack("الحساب", () => { sheetView = "account"; renderSheet(); }));

  const title = document.createElement("div");
  title.className = "sheet-title";
  title.textContent = "المحادثات السابقة";
  sheetContent.appendChild(title);

  if (historyList === null) {
    const loading = document.createElement("div");
    loading.className = "sheet-loading";
    loading.textContent = "جارِ التحميل...";
    sheetContent.appendChild(loading);

    try {
      const res = await fetch(`${AUTH_URL}/me/history`, { headers: authHeaders() });
      if (res.status === 401) { clearAuth(); sheetView = "login"; renderSheet(); return; }
      const data = await res.json();
      historyList = data.conversations || [];
    } catch {
      historyList = [];
    }
    if (sheetView === "history") renderSheet();
    return;
  }

  if (historyList.length === 0) {
    const empty = document.createElement("div");
    empty.className = "history-empty";
    empty.textContent = "لا توجد محادثات سابقة بعد.";
    sheetContent.appendChild(empty);
    return;
  }

  historyList.forEach(conv => {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "history-row";

    const preview = document.createElement("div");
    preview.className = "history-preview";
    preview.textContent = conv.preview || "محادثة";

    const meta = document.createElement("div");
    meta.className = "history-meta";
    meta.textContent = `${fmtDateTime(conv.last_message_at)} · ${conv.turn_count} رسالة`;

    row.appendChild(preview);
    row.appendChild(meta);
    row.onclick = () => {
      sheetView = "detail";
      historyDetail = null;
      openHistoryDetail(conv.session_id);
    };
    sheetContent.appendChild(row);
  });
}

// ── Patient journey timeline — GET /auth/me/timeline (PLAN_PHASE4_FINAL.md,
// 2026-09-22). Same fetch-once-and-cache pattern as renderHistoryList(). ──

const TIMELINE_TYPE_LABEL = {
  booking: "[حجز]", refill: "[تجديد وصفة]", complaint: "[شكوى]",
  second_opinion: "[رأي ثانٍ]", escalation: "[تحويل لموظف]", ticket: "[طلب]",
  triage: "[فحص أعراض]",
};

async function renderTimeline() {
  sheetContent.appendChild(makeBack("الحساب", () => { sheetView = "account"; renderSheet(); }));

  const title = document.createElement("div");
  title.className = "sheet-title";
  title.textContent = "سجل الأحداث";
  sheetContent.appendChild(title);

  if (timelineEvents === null) {
    const loading = document.createElement("div");
    loading.className = "sheet-loading";
    loading.textContent = "جارِ التحميل...";
    sheetContent.appendChild(loading);

    try {
      const res = await fetch(`${AUTH_URL}/me/timeline`, { headers: authHeaders() });
      if (res.status === 401) { clearAuth(); sheetView = "login"; renderSheet(); return; }
      const data = await res.json();
      timelineEvents = data.events || [];
    } catch {
      timelineEvents = [];
    }
    if (sheetView === "timeline") renderSheet();
    return;
  }

  if (timelineEvents.length === 0) {
    const empty = document.createElement("div");
    empty.className = "history-empty";
    empty.textContent = "لا توجد أحداث مسجلة بعد.";
    sheetContent.appendChild(empty);
    return;
  }

  timelineEvents.forEach(ev => {
    const row = document.createElement("div");
    row.className = "history-row";

    const preview = document.createElement("div");
    preview.className = "history-preview";
    preview.textContent = `${TIMELINE_TYPE_LABEL[ev.type] || "[حدث]"} ${ev.title}`;

    const detail = document.createElement("div");
    detail.className = "history-meta";
    detail.textContent = ev.detail || "";

    const meta = document.createElement("div");
    meta.className = "history-meta";
    meta.textContent = fmtDateTime(ev.created_at);

    row.appendChild(preview);
    row.appendChild(detail);
    row.appendChild(meta);
    sheetContent.appendChild(row);
  });
}

// ── History detail ───────────────────────────────────────────────────────────

async function openHistoryDetail(sessionId) {
  renderSheet();
  try {
    const res = await fetch(`${AUTH_URL}/me/history/${encodeURIComponent(sessionId)}`, { headers: authHeaders() });
    if (res.status === 401) { clearAuth(); sheetView = "login"; renderSheet(); return; }
    const data = await res.json();
    historyDetail = res.ok ? data : { session_id: sessionId, turns: [] };
  } catch {
    historyDetail = { session_id: sessionId, turns: [] };
  }
  if (sheetView === "detail") renderSheet();
}

function renderHistoryDetail() {
  sheetContent.appendChild(makeBack("المحادثات", () => { sheetView = "history"; renderSheet(); }));

  const title = document.createElement("div");
  title.className = "sheet-title";
  title.textContent = "تفاصيل المحادثة";
  sheetContent.appendChild(title);

  if (historyDetail === null) {
    const loading = document.createElement("div");
    loading.className = "sheet-loading";
    loading.textContent = "جارِ التحميل...";
    sheetContent.appendChild(loading);
    return;
  }

  const printBtn = document.createElement("button");
  printBtn.type = "button";
  printBtn.className = "history-print-btn";
  printBtn.textContent = "طباعة / حفظ كملف PDF";
  printBtn.onclick = () => window.print();
  sheetContent.appendChild(printBtn);

  const wrap = document.createElement("div");
  wrap.className = "history-transcript";

  historyDetail.turns.forEach(turn => {
    const block = document.createElement("div");
    block.className = "history-turn";

    const userMsg = document.createElement("div");
    userMsg.className = "message user";
    userMsg.innerHTML = '<div class="bubble"></div>';
    userMsg.querySelector(".bubble").textContent = turn.user_message;

    const botMsg = document.createElement("div");
    botMsg.className = "message bot";
    botMsg.innerHTML = '<div class="bubble"></div>';
    botMsg.querySelector(".bubble").textContent = turn.bot_reply;

    const time = document.createElement("div");
    time.className = "history-turn-time";
    time.textContent = fmtDateTime(turn.created_at);

    block.appendChild(userMsg);
    block.appendChild(botMsg);
    block.appendChild(time);
    wrap.appendChild(block);
  });

  sheetContent.appendChild(wrap);
}

// ── Proactive follow-up notifications — GET /auth/me/notifications
// (PLAN_PHASE4_FINAL.md, 2026-09-22). In-app only, checked once when the
// chat loads for a logged-in patient — surfaced as normal bot messages
// right after the static welcome bubble, then dismissed server-side so
// they don't repeat on the next visit. ─────────────────────────────────

async function showPendingNotifications() {
  if (!authToken) return;
  try {
    const res = await fetch(`${AUTH_URL}/me/notifications`, { headers: authHeaders() });
    if (!res.ok) return;
    const data = await res.json();
    for (const n of data.notifications || []) {
      appendMessage("bot", n.message);
      fetch(`${AUTH_URL}/me/notifications/${n.id}/dismiss`, { method: "POST", headers: authHeaders() }).catch(() => {});
    }
  } catch {
    // Silent — a missed reminder isn't worth surfacing an error over.
  }
}

// ── Offline banner + queue flush on reconnect (PLAN_PHASE4_FINAL.md's
// offline-first PWA, 2026-09-22) ────────────────────────────────────────

function updateOfflineBanner() {
  document.getElementById("offlineBanner").hidden = navigator.onLine;
}

window.addEventListener("online", () => {
  updateOfflineBanner();
  flushOfflineQueue((text, sessionId) =>
    fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    }).then(res => { if (!res.ok) throw new Error("sync failed"); })
  ).then((flushedCount) => {
    if (flushedCount > 0) appendMessage("bot", "تم استئناف الاتصال — تم إرسال طلباتك المعلّقة.");
  });
});
window.addEventListener("offline", updateOfflineBanner);
updateOfflineBanner();

showPendingNotifications();
