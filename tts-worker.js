// One Kokoro voice engine. The page runs one or two of these in parallel.
import { createSession, setVoice, hasVoice, generate } from './kokoro-core.js';

let ready = null;

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      ready = (async () => {
        const bytes = new Uint8Array(m.buf || await m.blob.arrayBuffer());
        await createSession(bytes);
      })();
      await ready;
      self.postMessage({ type: 'ready' });
    } else if (m.type === 'voice') {
      if (!hasVoice(m.name)) setVoice(m.name, m.buf);
      self.postMessage({ type: 'voiceok', name: m.name });
    } else if (m.type === 'gen') {
      await ready;
      const t0 = performance.now();
      const pcm = await generate(m.text, m.voice, m.speed);
      self.postMessage({ type: 'audio', id: m.id, pcm, ms: performance.now() - t0 }, [pcm.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, where: m.type, message: String(err && err.message || err) });
  }
};
