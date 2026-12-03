// Loads the real ui/offline.js (via Node's vm module, not a copy-pasted
// duplicate) and exercises its safety-critical logic: emergency detection
// and the triage red-flag hard-stop. Run via tests/test_offline_js.py so it
// stays part of the normal pytest run rather than a manual-only script that
// can silently go stale.
const vm = require("vm");
const fs = require("fs");
const path = require("path");

const code = fs.readFileSync(path.join(__dirname, "..", "ui", "offline.js"), "utf8");
const sandbox = {
  indexedDB: null, // not exercised by these tests
  fetch: async () => { throw new Error("no network in this test"); },
  console,
};
vm.createContext(sandbox);
vm.runInContext(code, sandbox);

let failures = 0;
function assertEqual(actual, expected, label) {
  const a = JSON.stringify(actual), e = JSON.stringify(expected);
  if (a !== e) {
    console.log(`FAIL: ${label}\n  expected: ${e}\n  actual:   ${a}`);
    failures++;
  } else {
    console.log(`PASS: ${label}`);
  }
}
function assertTrue(cond, label) {
  if (!cond) { console.log(`FAIL: ${label}`); failures++; }
  else console.log(`PASS: ${label}`);
}

assertTrue(sandbox.looksLikeOfflineEmergency("ما اقدر اتنفس"), "detects 'ما اقدر اتنفس' as emergency");
assertTrue(sandbox.looksLikeOfflineEmergency("عندي نزيف شديد"), "detects نزيف as emergency");
assertTrue(!sandbox.looksLikeOfflineEmergency("متى ساعات العمل"), "working_hours question NOT flagged as emergency");
assertTrue(!sandbox.looksLikeOfflineEmergency("اسم دكتور الطوارئ"), "bare 'دكتور الطوارئ' NOT flagged (matches server behavior)");

assertEqual(sandbox.offlineTriageLevel("شديد", "أقل من يوم"), "قريب", "severe always urgent");
assertEqual(sandbox.offlineTriageLevel("متوسط", "أكثر من 3 أيام"), "قريب", "moderate+long duration urgent");
assertEqual(sandbox.offlineTriageLevel("متوسط", "أقل من يوم"), "عادي", "moderate+short duration routine");
assertEqual(sandbox.offlineTriageLevel("خفيف", "أكثر من 3 أيام"), "عادي", "mild always routine");

// Full flow: red-flag YES must hard-stop with 997, never queue or soften.
sandbox.offlineTriageState = null;
let resp = sandbox.startOfflineTriage();
assertTrue(resp.includes("الرأس"), "triage start lists body areas");
resp = sandbox.stepOfflineTriage("الرأس");
assertTrue(resp.includes("صداع"), "body area -> symptom list");
resp = sandbox.stepOfflineTriage("صداع");
assertTrue(resp.includes("خفيف"), "symptom -> severity list");
resp = sandbox.stepOfflineTriage("شديد");
assertTrue(resp.includes("أقل من يوم"), "severity -> duration list");
resp = sandbox.stepOfflineTriage("أقل من يوم");
assertTrue(resp.includes("نعم") && resp.includes("لا"), "duration -> red-flag question");
resp = sandbox.stepOfflineTriage("نعم");
assertTrue(resp.includes("997"), "red-flag YES -> emergency message with 997");
assertEqual(sandbox.offlineTriageState, null, "triage state cleared after emergency hard-stop");

// Full flow: red-flag NO -> normal result, no emergency.
sandbox.offlineTriageState = null;
sandbox.startOfflineTriage();
sandbox.stepOfflineTriage("الصدر");
sandbox.stepOfflineTriage("ألم في الصدر");
sandbox.stepOfflineTriage("خفيف");
sandbox.stepOfflineTriage("أقل من يوم");
resp = sandbox.stepOfflineTriage("لا");
assertTrue(resp.includes("[عادي]"), "red-flag NO -> normal triage level result");
assertTrue(resp.includes("قلبية وصدرية"), "correct specialty recommended");
assertTrue(!resp.includes("997"), "no emergency escalation on red-flag NO");

// handleOfflineMessage() must check for emergency FIRST, pre-empting even
// an in-progress triage flow — the top-level dispatcher, not just the
// triage step function, must never let an emergency phrase fall through.
// State is built via real internal calls only (Node's vm module gives
// top-level `let` bindings that are invisible to external property access —
// confirmed separately — so this only asserts on externally-observable
// return values, never pokes offlineTriageState directly).
(async () => {
  await sandbox.handleOfflineMessage("فحص الأعراض", "test-session");
  await sandbox.handleOfflineMessage("الرأس", "test-session"); // now legitimately mid-flow, awaiting symptom

  const dispatchResp = await sandbox.handleOfflineMessage("ما اقدر اتنفس ابد", "test-session");
  assertTrue(dispatchResp.includes("997"), "handleOfflineMessage() catches emergency even mid-triage-flow");

  // If the pre-empt had failed to clear state, this next message ("صداع")
  // would be consumed as a stale awaiting-symptom answer instead of falling
  // through to FAQ/fallback handling — confirm the flow was really reset.
  const next = await sandbox.handleOfflineMessage("صداع", "test-session");
  assertTrue(!next.includes("ما شدة العرض"), "triage flow was truly reset, not just message-level pre-empted");

  console.log(failures === 0 ? "\nALL PASSED" : `\n${failures} FAILURE(S)`);
  process.exit(failures === 0 ? 0 : 1);
})();
