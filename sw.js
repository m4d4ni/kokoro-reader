// Offline start-up for a self-hosted copy of Kokoro Reader.
// The app files are kept on the phone, so the app opens without a connection.
// The voice model and books are stored by the app itself (IndexedDB), not here.
const CACHE = 'kokoro-reader-d8ce4352';
const SHELL = [
  './', 'index.html', 'kokoro-core.js', 'tts-worker.js', 'manifest.webmanifest',
  'kokoro-icon-180.png', 'kokoro-icon-192.png', 'kokoro-icon-512.png', 'apple-touch-icon.png',
  'lib/splash/drop.wasm', 'lib/splash/headphones-day.webp', 'lib/splash/headphones-night.webp', 'lib/splash/name-day.webp', 'lib/splash/name-night.webp',
  'lib/pdf.min.js', 'lib/pdf.worker.min.js', 'lib/phonemizer.js',
  'lib/ort.wasm.min.js', 'lib/ort-wasm-simd-threaded.js', 'lib/ort-wasm-simd-threaded.wasm',
];
// The app's own code changes with every release: always try the network first for it.
const CODE = /\/(index\.html|kokoro-core\.js|tts-worker\.js|manifest\.webmanifest)?$/;

self.addEventListener('install', e => {
  // cache: 'reload' skips the browser's HTTP cache, so a release never saves an outdated file.
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL.map(u => new Request(u, { cache: 'reload' })))).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});

const saved = req => caches.match(req, { ignoreSearch: true });

self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== location.origin) return;
  if (url.pathname.includes('/model/')) return; // large model parts go straight to the network
  if (e.request.mode === 'navigate') {
    e.respondWith(fetch(e.request, { cache: 'no-cache' }).then(r => { const copy = r.clone(); caches.open(CACHE).then(c => c.put('index.html', copy)); return r; })
      .catch(() => caches.match('index.html')));
    return;
  }
  if (CODE.test(url.pathname)) { // network first, saved copy when offline
    e.respondWith(fetch(e.request, { cache: 'no-cache' }).then(r => {
      if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(url.pathname.split('/').pop() || 'index.html', copy)); }
      return r;
    }).catch(() => saved(e.request)));
    return;
  }
  // Libraries, icons and voices do not change: saved copy first, then the network (and keep voice files).
  e.respondWith(saved(e.request).then(hit => hit || fetch(e.request).then(r => {
    if (r.ok && url.pathname.includes('/voices/')) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); }
    return r;
  })));
});
