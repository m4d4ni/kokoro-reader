// One Kokoro voice engine. The page runs one or two of these in parallel.
// The page opens this file as tts-worker.js?v=N; the same version is passed on to kokoro-core.js,
// so an older copy kept for offline use can never be mixed with newer code.
// Safari (26.4 and older) cannot loop over a ReadableStream with for await. The eSpeak library does
// that while unpacking its data, so add the missing piece before loading it.
if (typeof ReadableStream !== 'undefined' && !ReadableStream.prototype[Symbol.asyncIterator]) {
  ReadableStream.prototype[Symbol.asyncIterator] = async function* () {
    const reader = this.getReader();
    try { for (;;) { const { done, value } = await reader.read(); if (done) return; yield value; } }
    finally { reader.releaseLock(); }
  };
}

const core = import('./kokoro-core.js' + self.location.search);

let ready = null;

// Anything that goes wrong outside a request is reported too, so the page never waits in silence.
self.addEventListener('error', e => self.postMessage({ type: 'log', text: 'engine error: ' + (e.message || e) }));
self.addEventListener('unhandledrejection', e => self.postMessage({ type: 'log', text: 'engine error: ' + String((e.reason && e.reason.message) || e.reason) }));

self.onmessage = async (e) => {
  const m = e.data;
  try {
    const { createSession, setVoice, hasVoice, speakTogether, pack, checkText } = await core;
    if (m.type === 'init') {
      ready = (async () => {
        const bytes = new Uint8Array(m.buf || await m.blob.arrayBuffer());
        await createSession(bytes);
        // Make sure text can be turned into sounds, so a broken engine fails now instead of hanging later.
        await Promise.race([checkText(), new Promise((_, no) => setTimeout(() => no(new Error('The text-to-sounds part did not start within 20 s.')), 20000))]);
      })();
      await ready;
      self.postMessage({ type: 'ready' });
    } else if (m.type === 'voice') {
      if (!hasVoice(m.name)) setVoice(m.name, m.buf);
      self.postMessage({ type: 'voiceok', name: m.name });
    } else if (m.type === 'gen') {
      self.postMessage({ type: 'stage', id: m.id, stage: 'received', ms: 0 });
      await ready;
      const t0 = performance.now();
      const { pcm, at } = await speakTogether(m.texts, m.voice, (stage, n) => self.postMessage({ type: 'stage', id: m.id, stage, n, ms: performance.now() - t0 }));
      if (!pcm.length) throw new Error('no sound came back');
      const sound = pack(pcm).buffer;
      self.postMessage({ type: 'audio', id: m.id, sound, at, n: pcm.length, ms: performance.now() - t0 }, [sound]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, where: m.type, message: String(err && err.message || err) });
  }
};
