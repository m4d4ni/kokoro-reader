// Kokoro-82M text-to-speech core: text -> phonemes -> tokens -> audio.
// The text normalisation and phoneme clean-up follow kokoro-js (Apache-2.0, hexgrad / Xenova).
import * as ort from './lib/ort.wasm.min.js';
import { phonemize as espeak } from './lib/phonemizer.js';

export const SAMPLE_RATE = 24000;
const STYLE_DIM = 256;
const MAX_TOKENS = 510;

const VOCAB = {";":1,":":2,",":3,".":4,"!":5,"?":6,"—":9,"…":10,"\"":11,"(":12,")":13,"“":14,"”":15," ":16,"̃":17,"ʣ":18,"ʥ":19,"ʦ":20,"ʨ":21,"ᵝ":22,"ꭧ":23,"A":24,"I":25,"O":31,"Q":33,"S":35,"T":36,"W":39,"Y":41,"ᵊ":42,"a":43,"b":44,"c":45,"d":46,"e":47,"f":48,"h":50,"i":51,"j":52,"k":53,"l":54,"m":55,"n":56,"o":57,"p":58,"q":59,"r":60,"s":61,"t":62,"u":63,"v":64,"w":65,"x":66,"y":67,"z":68,"ɑ":69,"ɐ":70,"ɒ":71,"æ":72,"β":75,"ɔ":76,"ɕ":77,"ç":78,"ɖ":80,"ð":81,"ʤ":82,"ə":83,"ɚ":85,"ɛ":86,"ɜ":87,"ɟ":90,"ɡ":92,"ɥ":99,"ɨ":101,"ɪ":102,"ʝ":103,"ɯ":110,"ɰ":111,"ŋ":112,"ɳ":113,"ɲ":114,"ɴ":115,"ø":116,"ɸ":118,"θ":119,"œ":120,"ɹ":123,"ɾ":125,"ɻ":126,"ʁ":128,"ɽ":129,"ʂ":130,"ʃ":131,"ʈ":132,"ʧ":133,"ʊ":135,"ʋ":136,"ʌ":138,"ɣ":139,"ɤ":140,"χ":142,"ʎ":143,"ʒ":147,"ʔ":148,"ˈ":156,"ˌ":157,"ː":158,"ʰ":162,"ʲ":164,"↓":169,"→":171,"↗":172,"↘":173,"ᵻ":177};

// ---------- text normalisation ----------
function splitNum(m) {
  if (m.includes('.')) return m;
  if (m.includes(':')) {
    const [h, mm] = m.split(':').map(Number);
    return mm === 0 ? `${h} o'clock` : mm < 10 ? `${h} oh ${mm}` : `${h} ${mm}`;
  }
  const year = parseInt(m.slice(0, 4), 10);
  if (year < 1100 || year % 1000 < 10) return m;
  const left = m.slice(0, 2), right = parseInt(m.slice(2, 4), 10), s = m.endsWith('s') ? 's' : '';
  if (year % 1000 >= 100 && year % 1000 <= 999) {
    if (right === 0) return `${left} hundred${s}`;
    if (right < 10) return `${left} oh ${right}${s}`;
  }
  return `${left} ${right}${s}`;
}
function money(m) {
  const unit = m[0] === '$' ? 'dollar' : 'pound';
  if (isNaN(Number(m.slice(1)))) return `${m.slice(1)} ${unit}s`;
  if (!m.includes('.')) return `${m.slice(1)} ${unit}${m.slice(1) === '1' ? '' : 's'}`;
  const [b, c] = m.slice(1).split('.');
  const cents = parseInt(c.padEnd(2, '0'), 10);
  const sub = m[0] === '$' ? (cents === 1 ? 'cent' : 'cents') : (cents === 1 ? 'penny' : 'pence');
  return `${b} ${unit}${b === '1' ? '' : 's'} and ${cents} ${sub}`;
}
function decimal(m) { const [a, b] = m.split('.'); return `${a} point ${b.split('').join(' ')}`; }

function normalize(t) {
  return t
    .replace(/[‘’]/g, "'").replace(/«/g, '“').replace(/»/g, '”').replace(/[“”]/g, '"')
    .replace(/\(/g, '«').replace(/\)/g, '»')
    .replace(/[^\S \n]/g, ' ').replace(/  +/g, ' ')
    .replace(/\bD[Rr]\.(?= [A-Z])/g, 'Doctor')
    .replace(/\b(?:Mr\.|MR\.(?= [A-Z]))/g, 'Mister')
    .replace(/\b(?:Ms\.|MS\.(?= [A-Z]))/g, 'Miss')
    .replace(/\b(?:Mrs\.|MRS\.(?= [A-Z]))/g, 'Mrs')
    .replace(/\betc\.(?! [A-Z])/gi, 'etc')
    .replace(/\b(y)eah?\b/gi, "$1e'a")
    .replace(/\d*\.\d+|\b\d{4}s?\b|(?<!:)\b(?:[1-9]|1[0-2]):[0-5]\d\b(?!:)/g, splitNum)
    .replace(/(?<=\d),(?=\d)/g, '')
    .replace(/[$£]\d+(?:\.\d+)?(?: hundred| thousand| (?:[bm]|tr)illion)*\b|[$£]\d+\.\d\d?\b/gi, money)
    .replace(/\d*\.\d+/g, decimal)
    .replace(/(?<=\d)-(?=\d)/g, ' to ')
    .replace(/(?<=\d)S/g, ' S')
    .replace(/(?<=[BCDFGHJ-NP-TV-Z])'?s\b/g, "'S")
    .replace(/(?<=X')S\b/g, 's')
    .replace(/(?:[A-Za-z]\.){2,} [a-z]/g, m => m.replace(/\./g, '-'))
    .replace(/(?<=[A-Z])\.(?=[A-Z])/gi, '-')
    .trim();
}

const PUNCT = new RegExp(`(\\s*[${';:,.!?¡¿—…"«»“”(){}[]'.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}]+\\s*)+`, 'g');

export async function toPhonemes(text, lang = 'a') {
  text = normalize(text);
  const parts = [];
  let last = 0;
  for (const m of text.matchAll(PUNCT)) {
    if (last < m.index) parts.push({ p: false, t: text.slice(last, m.index) });
    if (m[0].length) parts.push({ p: true, t: m[0] });
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push({ p: false, t: text.slice(last) });
  const code = lang === 'a' ? 'en-us' : 'en';
  const out = [];
  for (const x of parts) out.push(x.p ? x.t : (await espeak(x.t, code)).join(' '));
  let ph = out.join('')
    .replace(/kəkˈoːɹoʊ/g, 'kˈoʊkəɹoʊ').replace(/kəkˈɔːɹəʊ/g, 'kˈəʊkəɹəʊ')
    .replace(/ʲ/g, 'j').replace(/r/g, 'ɹ').replace(/x/g, 'k').replace(/ɬ/g, 'l')
    .replace(/(?<=[a-zɹː])(?=hˈʌndɹɪd)/g, ' ')
    .replace(/ z(?=[;:,.!?¡¿—…"«»“” ]|$)/g, 'z');
  if (lang === 'a') ph = ph.replace(/(?<=nˈaɪn)ti(?!ː)/g, 'di');
  return ph.trim();
}

function tokenize(ph) {
  const ids = [];
  for (const ch of ph) if (VOCAB[ch] !== undefined) ids.push(VOCAB[ch]);
  return ids;
}

// Split an over-long phoneme string at the space closest to its middle.
function halve(ph) {
  const mid = ph.length >> 1;
  let cut = -1;
  for (let d = 0; d < mid; d++) {
    if (ph[mid + d] === ' ') { cut = mid + d; break; }
    if (ph[mid - d] === ' ') { cut = mid - d; break; }
  }
  if (cut < 0) cut = mid;
  return [ph.slice(0, cut).trim(), ph.slice(cut).trim()];
}

// ---------- model ----------
let session = null;
const voices = new Map();

export async function createSession(modelBytes) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = {
    mjs: new URL('./lib/ort-wasm-simd-threaded.js', import.meta.url).href,
    wasm: new URL('./lib/ort-wasm-simd-threaded.wasm', import.meta.url).href,
  };
  session = await ort.InferenceSession.create(modelBytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  return session;
}

// Start-up check: the text-to-sounds part (eSpeak) must work before the engine reports ready.
export async function checkText() {
  const p = await toPhonemes('Hello.', 'a');
  if (!p || !p.length) throw new Error('The text-to-sounds part gave no result.');
}

export function setVoice(name, buffer) { voices.set(name, new Float32Array(buffer)); }
export function hasVoice(name) { return voices.has(name); }

async function runIds(ids, voice, speed) {
  const style = voices.get(voice);
  const n = Math.min(ids.length, 509);
  const tokens = new ort.Tensor('int64', BigInt64Array.from([0, ...ids, 0].map(BigInt)), [1, ids.length + 2]);
  const s = new ort.Tensor('float32', style.slice(n * STYLE_DIM, (n + 1) * STYLE_DIM), [1, STYLE_DIM]);
  const sp = new ort.Tensor('float32', new Float32Array([speed]), [1]);
  const out = await session.run({ tokens, style: s, speed: sp });
  return out.audio.data;
}

async function speakPh(ph, voice, speed) {
  const ids = tokenize(ph);
  if (!ids.length) return new Float32Array(0);
  if (ids.length <= MAX_TOKENS) return runIds(ids, voice, speed);
  const [a, b] = halve(ph);
  const x = await speakPh(a, voice, speed), y = await speakPh(b, voice, speed);
  const z = new Float32Array(x.length + y.length); z.set(x); z.set(y, x.length);
  return z;
}

export async function generate(text, voice = 'af_heart', speed = 1, onStage) {
  const ph = await toPhonemes(text, voice[0] === 'b' ? 'b' : 'a');
  if (onStage) onStage('phonemes', ph.length);
  return trim(await speakPh(ph, voice, speed));
}

// Trim near-silence at both ends so sentences flow together naturally.
function trim(a) {
  const th = 0.004, pad = Math.round(SAMPLE_RATE * 0.04);
  let s = 0, e = a.length - 1;
  while (s < a.length && Math.abs(a[s]) < th) s++;
  while (e > s && Math.abs(a[e]) < th) e--;
  return a.slice(Math.max(0, s - pad), Math.min(a.length, e + pad));
}

// ---------- several sentences at once ----------
// Speaks sentences together, which is faster and sounds more natural, and finds where each one starts.
// Returns the sound and the start of every sentence, counted in samples.
export async function speakTogether(texts, voice = 'af_heart', onStage) {
  const lang = voice[0] === 'b' ? 'b' : 'a', ph = [];
  for (const t of texts) ph.push(await toPhonemes(t, lang));
  if (onStage) onStage('phonemes', ph.reduce((n, p) => n + p.length, 0));
  return speakList(ph, voice);
}
async function speakList(ph, voice) {
  const n = ph.map(p => tokenize(p).length), all = n.reduce((a, b) => a + b, 0) + ph.length - 1;
  if (ph.length > 1 && all > MAX_TOKENS) { // too long for one go: two halves
    const m = ph.length >> 1, a = await speakList(ph.slice(0, m), voice), b = await speakList(ph.slice(m), voice), gap = SAMPLE_RATE * 0.12;
    const pcm = new Float32Array(a.pcm.length + gap + b.pcm.length); pcm.set(a.pcm); pcm.set(b.pcm, a.pcm.length + gap);
    return { pcm, at: [...a.at, ...b.at.map(x => x + a.pcm.length + gap)] };
  }
  const pcm = trim(await speakPh(ph.join(' '), voice, 1));
  return { pcm, at: starts(pcm, n) };
}
// Sentence starts: every pause in the sound is a candidate. A long pause close to where the sentence should start
// (going by the number of sounds before it) wins.
export function starts(pcm, n) {
  if (n.length < 2) return [0];
  const step = SAMPLE_RATE / 100, frames = Math.floor(pcm.length / step), runs = [];
  let from = -1;
  for (let f = 0; f <= frames; f++) {
    let e = 0; if (f < frames) for (let k = f * step; k < (f + 1) * step; k++) e += pcm[k] * pcm[k];
    const quiet = f < frames && Math.sqrt(e / step) < 0.006;
    if (quiet && from < 0) from = f; else if (!quiet && from >= 0) { if (f - from >= 6 && from > 0 && f < frames) runs.push([from, f]); from = -1; }
  }
  const total = n.reduce((a, b) => a + b + 4, 0), want = []; let acc = 0;
  for (let j = 0; j < n.length - 1; j++) { acc += n[j] + 4; want.push(acc / total * frames); }
  // best choice of one pause per boundary, in order
  const cost = (r, w) => Math.abs((r[0] + r[1]) / 2 - w) - Math.min(60, r[1] - r[0]) * 3;
  let row = runs.map(r => [cost(r, want[0]), null]); const back = [row];
  for (let j = 1; j < want.length; j++) {
    let best = null; const next = [];
    runs.forEach((r, k) => { next.push(best === null ? [Infinity, null] : [row[best][0] + cost(r, want[j]), best]); if (best === null || row[k][0] < row[best][0]) best = k; });
    back.push(next); row = next;
  }
  let k = -1; row.forEach((c, i) => { if (c[0] < Infinity && (k < 0 || c[0] < row[k][0])) k = i; });
  const at = new Array(n.length).fill(0);
  if (k < 0) want.forEach((w, j) => { at[j + 1] = Math.round(w * step); }); // no clear pauses: go by the number of sounds
  else for (let j = want.length - 1; j >= 0; j--) { at[j + 1] = Math.max(0, runs[k][1] * step - step * 4); k = back[j][k][1]; }
  return at;
}

// ---------- saved sound ----------
// Speech is kept small in a simple way that needs no browser support: a short prediction from the last four samples, and
// 4 bits for what the prediction missed (the idea of "Quite OK Audio", qoaformat.org). 12.6 KB for a second, 45 MB an hour.
// index.html has the matching reader, unpack(). Change both together, and only with a new key for the saved parts.
const STEP = Array.from({ length: 16 }, (_, s) => [0.5, 1.5, 2.5, 3.6, 4.9, 6.4, 8.4, 11].map(m => Math.max(1, Math.round((s + 1) ** 2.75 * 0.72 * m))));
export function pack(pcm) {
  const n = pcm.length, out = new Uint8Array(4 + Math.ceil(Math.ceil(n / 20) * 21 / 2)), x = new Int32Array(20), code = new Uint8Array(20);
  new DataView(out.buffer).setUint32(0, n);
  let w = [0, 0, -8192, 16384], h = [0, 0, 0, 0], prev = 0, o = 8; // o counts half bytes
  const put = v => { out[o >> 1] |= o & 1 ? v : v << 4; o++; };
  for (let at = 0; at < n; at += 20) {
    for (let k = 0; k < 20; k++) x[k] = at + k < n ? Math.round(Math.max(-1, Math.min(1, pcm[at + k])) * 32767) : 0;
    let best = Infinity, bs = 0, bw = w, bh = h, bc = null;
    for (let t = 0; t < 16; t++) { // try every step size, keep the one with the least noise
      const s = (t + prev) & 15, D = STEP[s]; let [w0, w1, w2, w3] = w, [h0, h1, h2, h3] = h, err = 0;
      for (let k = 0; k < 20; k++) {
        const p = Math.floor((w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3) / 8192), r = x[k] - p, a = r < 0 ? -r : r;
        let c = a * 2 < D[3] + D[4] ? (a * 2 < D[1] + D[2] ? (a * 2 < D[0] + D[1] ? 0 : 1) : a * 2 < D[2] + D[3] ? 2 : 3) : a * 2 < D[5] + D[6] ? (a * 2 < D[4] + D[5] ? 4 : 5) : a * 2 < D[6] + D[7] ? 6 : 7;
        const d = r < 0 ? -D[c] : D[c], y = Math.max(-32768, Math.min(32767, p + d)), e = x[k] - y, big = (w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3) / 262144 - 2303;
        err += e * e + (big > 0 ? big * big : 0); if (err > best) break;
        code[k] = r < 0 ? c + 8 : c; const u = d >> 4;
        w0 += h0 < 0 ? -u : u; w1 += h1 < 0 ? -u : u; w2 += h2 < 0 ? -u : u; w3 += h3 < 0 ? -u : u; h0 = h1; h1 = h2; h2 = h3; h3 = y;
      }
      if (err < best) { best = err; bs = s; bw = [w0, w1, w2, w3]; bh = [h0, h1, h2, h3]; bc = code.slice(); }
    }
    w = bw; h = bh; prev = bs; put(bs); for (let k = 0; k < 20; k++) put(bc[k]);
  }
  return out;
}
