// The dashboard as an app: it keeps a copy of the page and of the files the page loads, so that it
// still opens without a connection. Each request goes to the network first and the kept copy is used
// only when that fails, so while online the page is never older than the site.
"use strict";

const KEEP = "momentum-lab-1";
const SHELL = ["./", "manifest.webmanifest", "icons/icon-192.png", "icons/icon-512.png"];

// one copy per file: a shared link that carries ?utm_source=... is kept as the page itself
const key = (url) => {
  const u = new URL(url, self.location.href);
  u.search = "";
  u.hash = "";
  return u.href;
};

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(KEEP).then((cache) => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.keys()
    .then((names) => Promise.all(names.filter((name) => name !== KEEP).map((name) => caches.delete(name))))
    .then(() => self.clients.claim()));
});

// On the first visit the page loads its files before this worker runs, so it sends their addresses.
self.addEventListener("message", (event) => {
  const files = event.data && Array.isArray(event.data.keep) ? event.data.keep : [];
  event.waitUntil(caches.open(KEEP).then((cache) => Promise.all(files
    .filter((url) => new URL(url).origin === self.location.origin)
    .map((url) => cache.match(key(url))
      .then((kept) => kept || fetch(url).then((response) => { if (response.ok) return cache.put(key(url), response); }))
      .catch(() => {})))));
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  // the page's look for new numbers (cache: "no-store") must not replace the kept files: it passes by
  if (request.method !== "GET" || request.cache === "no-store" || new URL(request.url).origin !== self.location.origin) return;
  event.respondWith(fetch(request).then((response) => {
    if (response.ok && response.type === "basic") {
      const copy = response.clone();
      event.waitUntil(caches.open(KEEP).then((cache) => cache.put(key(request.url), copy)));
    }
    return response;
  }).catch(() => caches.match(key(request.url), { ignoreVary: true })
    .then((kept) => kept || (request.mode === "navigate" ? caches.match(key("./"), { ignoreVary: true }) : undefined))
    .then((kept) => kept || Response.error())));
});
