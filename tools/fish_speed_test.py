# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#   "kokoro-onnx>=0.6.1",
#   "mlx-speech==0.6.0; sys_platform == 'darwin' and platform_machine == 'arm64'",
#   "tokenizers>=0.22.2,<1.0",
#   "pymupdf>=1.24",
#   "soundfile>=0.12",
#   "numpy>=2.0",
#   "imageio-ffmpeg>=0.5",
# ]
# ///
"""
Fish speed test: which way of running the Fish voice is fastest on this Mac?

Put this file next to pdf2audiobook.py, plug the Mac in, close heavy apps, then:

    uv run fish_speed_test.py                 # about 10 to 20 minutes
    uv run fish_speed_test.py --quick         # shorter, rougher numbers
    uv run fish_speed_test.py --batches 4,8   # only these batch sizes

It speaks the same kind of text in three ways and prints how fast each one is:
  1. one at a time   what the converter does today
  2. two at once     two separate copies of the model, like converting two chapters in parallel
  3. batches         one copy of the model speaking 4, 8 or 16 passages together

Nothing in the converter is changed. The recordings are saved in "fish-speed-test" so you can listen.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

import pdf2audiobook as p2a

# Alice's Adventures in Wonderland, chapter 1 (public domain)
TEXT = """Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do. Once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it, "and what is the use of a book," thought Alice, "without pictures or conversations?"

So she was considering in her own mind, as well as she could, for the hot day made her feel very sleepy and stupid, whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies, when suddenly a White Rabbit with pink eyes ran close by her.

There was nothing so very remarkable in that; nor did Alice think it so very much out of the way to hear the Rabbit say to itself, "Oh dear! Oh dear! I shall be late!" But when the Rabbit actually took a watch out of its waistcoat-pocket, and looked at it, and then hurried on, Alice started to her feet.

In another moment down went Alice after it, never once considering how in the world she was to get out again.

The rabbit-hole went straight on like a tunnel for some way, and then dipped suddenly down, so suddenly that Alice had not a moment to think about stopping herself before she found herself falling down a very deep well.

Either the well was very deep, or she fell very slowly, for she had plenty of time as she went down to look about her and to wonder what was going to happen next. First, she tried to look down and make out what she was coming to, but it was too dark to see anything.

She took down a jar from one of the shelves as she passed; it was labelled "Orange Marmalade", but to her great disappointment it was empty. She did not like to drop the jar for fear of killing somebody underneath, so managed to put it into one of the cupboards as she fell past it.

"Well!" thought Alice to herself, "after such a fall as this, I shall think nothing of tumbling down stairs! How brave they'll all think me at home!"

Down, down, down. Would the fall never come to an end? "I wonder how many miles I've fallen by this time?" she said aloud. "I must be getting somewhere near the centre of the earth."

Alice was not a bit hurt, and she jumped up on to her feet in a moment. She looked up, but it was all dark overhead; before her was another long passage, and the White Rabbit was still in sight, hurrying down it.

There were doors all round the hall, but they were all locked; and when Alice had been all the way down one side and up the other, trying every door, she walked sadly down the middle, wondering how she was ever to get out again.

Suddenly she came upon a little three-legged table, all made of solid glass; there was nothing on it except a tiny golden key, and Alice's first thought was that it might belong to one of the doors of the hall."""


# --------------------------------------------------------------------------- batching
class BatchFish:
    """Speak many passages together on one copy of Fish S2 Pro.

    For every slice of sound the Mac has to read the whole 5 GB model from memory. Alone, one passage
    pays for that read; in a batch, all passages share it. When a passage ends, the next one takes its
    place, so the batch stays full until the text runs out.

    Each passage keeps its own positions and its own mask, so it never sees its neighbours: the result
    is the same as speaking it alone.
    """

    def __init__(self, engine):  # engine: pdf2audiobook.FishEngine
        import mlx.core as mx
        import mlx_speech.generation.fish_s2_pro as gen
        from mlx_speech.models.fish_s2_pro.cache import KVCache
        from mlx_speech.models.fish_s2_pro.model import ForwardResult

        self.mx, self.gen, self.KVCache, self.Result = mx, gen, KVCache, ForwardResult
        self.rt, self.ref, self.sr = engine.model._runtime, engine.ref, engine.sr
        self.fps = 44100 / 2048  # slices of sound per second

    # one step of the model for all rows; every row has its own position and mask
    def _forward(self, frame, positions, cache, mask):
        mx, m = self.mx, self.rt.model
        tc = self.rt.config.text_config
        inv = 1.0 / (float(tc.rope_base) ** (mx.arange(0, tc.head_dim, 2, dtype=mx.float32) / float(tc.head_dim)))
        ang = mx.array(positions, dtype=mx.float32)[:, None] * inv[None, :]
        cos, sin = mx.cos(ang)[:, None, None, :], mx.sin(ang)[:, None, None, :]

        def rotate(x):
            p = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
            c, s = cos.astype(x.dtype), sin.astype(x.dtype)
            a, b = p[..., 0], p[..., 1]
            return mx.stack([a * c - b * s, b * c + a * s], axis=-1).reshape(x.shape).astype(x.dtype)

        x = m._embed(frame)
        for i, layer in enumerate(m.layers):
            at = layer.attention
            h = layer.attention_norm(x)
            B, L, _ = h.shape
            q, k, v = mx.split(at.wqkv(h), [at.q_size, at.q_size + at.kv_size], axis=-1)
            q = q.reshape(B, L, at.n_head, at.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, L, at.n_local_heads, at.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, L, at.n_local_heads, at.head_dim).transpose(0, 2, 1, 3)
            if hasattr(at, "q_norm"):
                q, k = at.q_norm(q), at.k_norm(k)
            q, k = rotate(q), rotate(k)
            cache.update(i, k, v)
            k, v = cache.get(i)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=at.scale, mask=mask)
            x = x + at.wo(o.transpose(0, 2, 1, 3).reshape(B, L, at.n_head * at.head_dim))
            x = x + layer.feed_forward(layer.ffn_norm(x))
        out = m.norm(x)
        return self.Result(logits=m.embeddings.as_linear(out), hidden_states=m.fast_project_in(out))

    def _merge(self, cache, valid, keep, fresh):
        """New cache holding the kept rows plus freshly started ones, with unused slots squeezed out."""
        mx = self.mx
        slots = [np.flatnonzero(valid[r]) for r in keep]
        sizes = [len(s) for s in slots] + [c.offset for c in fresh]
        T = max(sizes)
        n_layers = self.rt.config.text_config.n_layer
        out = self.KVCache(n_layers, self.rt.config.text_config.dim, max_length=1 << 20)
        idx = None
        if keep:
            pad = np.zeros((len(keep), T), dtype=np.int32)
            for r, s in enumerate(slots):
                pad[r, :len(s)] = s
            idx = mx.array(pad)[:, None, :, None]
            rows = mx.array(np.array(keep, dtype=np.int32))
        for i in range(n_layers):
            both = []
            for which in (0, 1):
                part = []
                if keep:
                    a = cache.get(i)[which][rows]
                    part.append(mx.take_along_axis(a, mx.broadcast_to(idx, (a.shape[0], a.shape[1], T, a.shape[3])), axis=2))
                for c in fresh:
                    a = c.get(i)[which]
                    gap = T - a.shape[2]
                    part.append(mx.pad(a, [(0, 0), (0, 0), (0, gap), (0, 0)]) if gap else a)
                both.append(mx.concatenate(part, axis=0))
            mx.eval(both)
            out.update(i, *both)
            mx.eval(out._keys[i], out._values[i])
            if cache is not None:
                cache._keys[i] = cache._values[i] = None  # free the old layer before the next one
        nv = np.zeros((len(sizes), T), dtype=bool)
        for r, n in enumerate(sizes):
            nv[r, :n] = True
        return out, nv

    def codes(self, jobs, size):
        """jobs: (key, text, most slices allowed). Yields (key, codes) as passages finish."""
        mx, gen, rt = self.mx, self.gen, self.rt
        nq = rt.config.audio_decoder_config.num_codebooks
        fast = rt._compiled_fast_forward()
        jobs = deque(jobs)
        rows, cache, valid, hidden = [], None, None, None  # rows: one dict per passage being spoken
        while True:
            # 1. drop finished passages and start new ones in their place
            keep = [r for r, row in enumerate(rows) if not row["done"]]
            fresh, new_rows, hs = [], [], []
            while jobs and len(keep) + len(fresh) < size:
                key, text, cap = jobs.popleft()
                prompt = rt._build_generation_prompt(text, reference_text=self.ref.reference_text,
                                                     reference_codes=self.ref.reference_codes)
                c, fw = rt._prefill(prompt, 1)
                pair, h = rt._sample_semantic_pair(fw), fw.hidden_states[:, -1:, :]
                mx.eval(pair, h)
                fresh.append(c)
                hs.append(h)
                new_rows.append({"key": key, "cap": cap, "pos": c.offset, "pick": pair.tolist(),
                                 "recent": [], "out": [], "done": False})
            if not keep and not fresh:
                return
            if fresh or len(keep) < len(rows):
                hidden = mx.concatenate(([hidden[mx.array(keep)]] if keep else []) + hs, axis=0)
                mx.eval(hidden)
                cache, valid = self._merge(cache, valid, keep, fresh)
                rows = [rows[r] for r in keep] + new_rows

            # 2. choose the next slice for every passage (same rules as the library)
            for row in rows:
                main, fallback = row["pick"]
                row["token"] = t = fallback if main in row["recent"] else main
                if t in rt._stop_ids or len(row["out"]) >= row["cap"]:
                    row["done"] = True
            if any(row["done"] for row in rows):
                for row in rows:
                    if row["done"]:
                        yield row["key"], (np.stack(row["out"], axis=1) if row["out"] else np.zeros((nq, 0), np.int32))
                continue  # nothing was spoken yet, so the others simply carry on
            tokens = np.array([row["token"] for row in rows], dtype=np.int32)
            cb = mx.array(np.array([rt._semantic_code_from_token_id(int(t)) for t in tokens], dtype=np.int32)[:, None])
            for _ in range(1, nq):
                nxt = gen._sample_token(fast(hidden, cb), temperature=gen._DEFAULT_TEMPERATURE,
                                        top_p=gen._DEFAULT_TOP_P, top_k=gen._DEFAULT_TOP_K)
                cb = mx.concatenate([cb, nxt[:, None]], axis=1)
            frame = mx.concatenate([mx.array(tokens[:, None]), cb], axis=1)[:, :, None]

            # 3. one step of the big model for all passages together
            valid = np.concatenate([valid, np.ones((len(rows), 1), dtype=bool)], axis=1)
            mask = None if valid.all() else mx.array(valid)[:, None, None, :]
            fw = self._forward(frame, [row["pos"] for row in rows], cache, mask)
            hidden, pair = fw.hidden_states, rt._sample_semantic_pair(fw)
            mx.eval(pair, hidden, cb)
            picks, n = pair.tolist(), len(rows)
            for r, (row, c) in enumerate(zip(rows, np.array(cb))):
                row["out"].append(c)
                row["recent"] = (row["recent"] + [row["token"]])[-gen._RAS_WINDOW:]
                row["pick"] = [picks[r], picks[n + r]]
                row["pos"] += 1

    def say_all(self, texts, size):
        """Yields (index, sound) as passages finish. Odd ones (cut off or rambling) are spoken again, as today."""
        mx = self.mx
        clean = [p2a.re.sub(r"\s*\[([^\]]*)\]", r", \1,", p2a.speakable(t)) for t in texts]
        expect = [len(t) / 15.0 for t in clean]
        cap = [int((2.2 * e + 1) * self.fps) + 20 for e in expect]
        best, todo = {}, list(range(len(texts)))
        for attempt in range(3):
            again = []
            for i, codes in self.codes([(i, clean[i], cap[i]) for i in todo], size):
                a = np.zeros(0, np.float32)
                if codes.shape[1]:
                    a = p2a.trim(np.asarray(self.rt.codec.decode(mx.array(codes)), dtype=np.float32).reshape(-1), self.sr)
                dur = len(a) / self.sr
                if i not in best or abs(dur - expect[i]) < abs(len(best[i]) / self.sr - expect[i]):
                    best[i] = a
                if attempt < 2 and not (0.45 * expect[i] <= dur <= 2.2 * expect[i] + 1):
                    again.append(i)
                else:
                    yield i, best[i]
            todo = again
            if not todo:
                break


# --------------------------------------------------------------------------- the test
def passages(n):
    base = [" ".join(g) for para in TEXT.split("\n\n") for g in p2a.groups(p2a.sentences(para))]
    return [base[i % len(base)] for i in range(n)]


def memory_gb():
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3


def save(folder, name, clips, sr):
    import soundfile as sf

    gap = np.zeros(int(sr * 0.45), np.float32)
    sf.write(str(folder / f"{name}.wav"), np.concatenate([x for c in clips for x in (c, gap)]), sr, subtype="PCM_16")


def worker(a):
    """A separate copy of the model for the 'two at once' test: load, wait for the start signal, speak."""
    eng = p2a.FishEngine(a.voice, None, None, a.folder)
    eng.say("Ready now.")
    print("READY", flush=True)
    sys.stdin.readline()
    sec = sum(len(eng.say(t)) / eng.sr for t in json.loads(a.worker))
    print("DONE " + json.dumps(sec), flush=True)


def two_at_once(a, texts):
    procs = [subprocess.Popen([sys.executable, __file__, "--voice", a.voice, "--worker", json.dumps(texts[k::2])],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for k in range(2)]

    def wait_for(p, word):
        for line in p.stdout:
            if line.startswith(word):
                return line[len(word):].strip()
        raise RuntimeError("one of the two copies stopped, probably not enough memory")

    try:
        for p in procs:
            wait_for(p, "READY")
        t0 = time.time()
        for p in procs:
            p.stdin.write("go\n")
            p.stdin.flush()
        sec = sum(json.loads(wait_for(p, "DONE")) for p in procs)
        return sec, time.time() - t0
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
            p.wait()


def main():
    ap = argparse.ArgumentParser(description="Find the fastest way to run the Fish voice on this Mac.")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--batches", default="4,8,16", help="batch sizes to try (default 4,8,16)")
    ap.add_argument("--quick", action="store_true", help="less text: faster, but rougher numbers")
    ap.add_argument("--skip-two", action="store_true", help="skip the test with two copies of the model")
    ap.add_argument("--force-two", action="store_true", help="run that test even with little memory")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.folder = Path("fish-speed-test").resolve()
    a.folder.mkdir(exist_ok=True)
    if a.worker:
        return worker(a)

    ram = memory_gb()
    print(f"This Mac: {ram:.0f} GB memory")
    results = []  # (name, speech seconds, time, peak memory GB)

    def report(name, sec, took, peak=None):
        results.append((name, sec, took, peak))
        print(f"  {name}: {sec:.0f} s of speech in {took:.0f} s = {sec / took:.2f}x real time"
              + (f", {peak:.1f} GB memory" if peak else ""), flush=True)

    n1 = 2 if a.quick else 4

    # The two separate copies go first, before this program loads its own copy.
    if a.skip_two:
        pass
    elif ram < 23 and not a.force_two:
        print("Skipping 'two at once': two copies of the model need about 14 GB, which is too much for this Mac.")
    else:
        print("\nTwo separate copies at once (like two chapters in parallel) ...", flush=True)
        # this makes the voice sample if it is missing, so the two copies do not both try to
        try:
            ref = a.folder / f"voice-ref-{a.voice}.wav"
            if not ref.exists():
                import soundfile as sf

                k = p2a.KokoroEngine(a.voice, 1.0)
                sf.write(str(ref), p2a.trim(k.say(p2a.REF_TEXT), k.sr), k.sr, subtype="PCM_16")
            report("two at once", *two_at_once(a, passages(2 * n1)))
        except Exception as e:
            print(f"  did not work: {e}")

    import mlx.core as mx

    eng = p2a.FishEngine(a.voice, None, None, a.folder)
    eng.say("Ready now.")
    print("\nOne at a time (today) ...", flush=True)
    mx.reset_peak_memory()
    t0 = time.time()
    clips = [eng.say(t) for t in passages(n1)]
    report("one at a time", sum(map(len, clips)) / eng.sr, time.time() - t0, mx.get_peak_memory() / 1024 ** 3)
    save(a.folder, "one at a time", clips, eng.sr)

    bf = BatchFish(eng)
    for size in [int(x) for x in a.batches.split(",") if x.strip()]:
        if size > 8 and ram < 23:
            print(f"\nSkipping batch of {size}: this Mac has {ram:.0f} GB memory.")
            continue
        print(f"\nBatch of {size} ...", flush=True)
        texts = passages(size if a.quick else 2 * size)
        mx.clear_cache()
        mx.reset_peak_memory()
        out, t0 = {}, time.time()
        try:
            for i, clip in bf.say_all(texts, size):
                out[i] = clip
                print(f"\r  {len(out)} of {len(texts)} passages", end="", flush=True)
            print("\r", end="")
            report(f"batch of {size}", sum(map(len, out.values())) / eng.sr, time.time() - t0, mx.get_peak_memory() / 1024 ** 3)
            save(a.folder, f"batch of {size}", [out[i] for i in sorted(out)], eng.sr)
        except Exception as e:
            print(f"\n  did not work: {type(e).__name__}: {e}")

    base = next(s / t for n, s, t, _ in results if n == "one at a time")
    print("\n" + "=" * 66)
    print(f"{'Method':<18}{'Speed':>10}{'vs today':>11}{'Memory':>10}{'10-hour book':>16}")
    for n, s, t, m in sorted(results, key=lambda r: r[1] / r[2]):
        x = s / t
        print(f"{n:<18}{x:>9.2f}x{x / base:>10.1f}x{(f'{m:.1f} GB' if m else ''):>10}{10 / x:>11.1f} hours")
    print("=" * 66)
    print(f"Listen to the recordings in: {a.folder}")
    print("Please check that the batch recordings sound as good as 'one at a time', then copy this table to Claude.")


if __name__ == "__main__":
    main()
