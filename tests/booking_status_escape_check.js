// Extracts and exercises ui/booking_status.html's escapeHtml() directly out
// of the real file's inline <script> block (not a copy-pasted duplicate),
// via a minimal document.createElement shim that mirrors a real browser's
// textContent -> innerHTML entity-escaping (&, <, >, ", ') closely enough to
// catch the XSS-shaped inputs this function exists to defuse.
const vm = require("vm");
const fs = require("fs");
const path = require("path");

const html = fs.readFileSync(path.join(__dirname, "..", "ui", "booking_status.html"), "utf8");
const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
if (!scriptMatch) { console.log("FAIL: could not find inline <script> block"); process.exit(1); }
const code = scriptMatch[1];

function fakeEscape(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const sandbox = {
  document: {
    createElement: () => {
      const el = { _text: "" };
      Object.defineProperty(el, "textContent", {
        set(v) { this._text = v ?? ""; },
        get() { return this._text; },
      });
      Object.defineProperty(el, "innerHTML", {
        get() { return fakeEscape(this._text); },
      });
      return el;
    },
    getElementById: () => null,
    addEventListener: () => {},
  },
  window: { location: { protocol: "http:", hostname: "localhost" } },
  console,
};
vm.createContext(sandbox);
vm.runInContext(code, sandbox);

let failures = 0;
function assertTrue(cond, label) {
  if (!cond) { console.log(`FAIL: ${label}`); failures++; }
  else console.log(`PASS: ${label}`);
}

const payload = '<script>alert(1)</script>';
const escaped = sandbox.escapeHtml(payload);
assertTrue(!escaped.includes("<script>"), "escapeHtml neutralizes a raw <script> tag");
assertTrue(escaped.includes("&lt;script&gt;"), "escapeHtml produces the expected entity-escaped form");

const attrPayload = '"><img src=x onerror=alert(1)>';
const escapedAttr = sandbox.escapeHtml(attrPayload);
assertTrue(!escapedAttr.includes('"><img'), "escapeHtml neutralizes an attribute-breakout payload");

assertTrue(sandbox.escapeHtml(null) === "", "escapeHtml(null) is empty string, not the literal 'null'");
assertTrue(sandbox.escapeHtml(undefined) === "", "escapeHtml(undefined) is empty string, not the literal 'undefined'");
assertTrue(sandbox.escapeHtml("د. سلطان القرني") === "د. سلطان القرني", "ordinary Arabic text passes through unchanged");

process.exit(failures > 0 ? 1 : 0);
