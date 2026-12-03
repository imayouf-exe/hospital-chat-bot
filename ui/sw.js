// PLAN_PHASE4_FINAL.md's offline-first PWA (2026-09-22). Only caches the
// static app shell and the public /faq list (GET, no auth, safe to cache) —
// never caches /chat or any POST endpoint. Offline chat/booking/refill
// handling lives in ui/offline.js, run by the page itself, not here.

// Bump this on every deploy that touches a SHELL_FILES entry — the
// activate handler below deletes any cache under a different name, which
// is the only thing that actually evicts a stale cached copy. Learned this
// the hard way: v1 shipped app.js with a real bug (API URL hardcoded to
// 127.0.0.1, broken on any device other than the server itself); the fix
// landed in app.js, but cache-first meant already-visited clients kept
// serving the cached broken copy indefinitely, invisible to a normal
// reload. Switched shell files to network-first (below) specifically so
// this class of bug can never silently persist past a deploy again — the
// cache is now purely an offline fallback, never preferred over a live copy.
const CACHE_NAME = "raaya-shell-v5";
const SHELL_FILES = ["/", "/index.html", "/app.js", "/style.css", "/manifest.json", "/offline.js"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_FILES))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((names) =>
      Promise.all(names.filter((n) => n !== CACHE_NAME).map((n) => caches.delete(n)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);

  // Never intercept anything other than same-origin GET requests — API
  // calls (POST /chat, /chat/voice, /chat/lab-image, all /staff/*, all
  // /auth/*) must always hit the network directly, or fail naturally so
  // ui/app.js's own offline handling can take over. A service worker
  // silently "handling" a POST would be far more dangerous than just
  // letting it fail visibly.
  if (event.request.method !== "GET" || url.origin !== self.location.origin) {
    return;
  }

  if (url.pathname === "/faq") {
    // Network-first: always prefer fresh FAQ data when online, but keep
    // the last successful copy available for ui/offline.js's offline
    // search when the network call fails.
    event.respondWith(
      fetch(event.request)
        .then((res) => {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
          return res;
        })
        .catch(() => caches.match(event.request))
    );
    return;
  }

  if (SHELL_FILES.includes(url.pathname)) {
    // Network-first, same as /faq above (not cache-first) — a live copy is
    // always correct; the cache exists purely so offline has something to
    // fall back to, never so an online client gets served something stale.
    event.respondWith(
      fetch(event.request)
        .then((res) => {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
          return res;
        })
        .catch(() => caches.match(event.request))
    );
  }
});
