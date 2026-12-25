# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#   "kokoro-onnx>=0.6.1",
#   "mlx-speech==0.6.0; sys_platform == 'darwin' and platform_machine == 'arm64'",  # exact version: BatchFish uses its inner parts
#   "tokenizers>=0.22.2,<1.0",  # tokenizers 1.0 removed a function the Fish engine uses
#   "pymupdf>=1.24",
#   "soundfile>=0.12",
#   "numpy>=2.0",
#   "imageio-ffmpeg>=0.5",
# ]
# ///
"""
pdf2audiobook: turn a PDF book into an audiobook (.m4b with chapters).

Two voice engines, both running fully on your Mac:
  kokoro  (default) Kokoro-82M: fast, 28 voices, 310 MB download.
  fish    Fish Audio S2 Pro (8-bit MLX): more natural and expressive, slower,
          about 5 GB download, Apple Silicon only. It clones a narrator voice: by default
          a Kokoro voice (--voice), or your own recording (--ref-audio and --ref-text).

    uv run pdf2audiobook.py "My Book.pdf"                         # Kokoro, voice af_heart
    uv run pdf2audiobook.py "My Book.pdf" --text-only             # check the cleaned text first
    uv run pdf2audiobook.py "My Book.pdf" --preview               # first ~3 minutes only
    uv run pdf2audiobook.py "My Book.pdf" --engine fish --preview # try the better voice
    uv run pdf2audiobook.py "My Book.pdf" --engine fish --batch 16 # fastest, needs about 11 GB of memory
    uv run pdf2audiobook.py "My Book.pdf" --voice bm_george --speed 1.1 --pages 7-312
    uv run pdf2audiobook.py --list-voices

The clean-up removes running headers and footers, page numbers, footnotes and citation marks,
rejoins words split across lines and rebuilds paragraphs. Chapters come from the book's headings.
If the run is interrupted, run the same command again: finished chapters are kept.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

SR = 24000
MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
CACHE = Path(os.environ.get("KOKORO_CACHE", Path.home() / ".cache" / "kokoro-audiobook"))

VOICES = {
    "af_heart": "American, female, warm (best)", "af_bella": "American, female, bright", "af_nicole": "American, female, soft",
    "af_aoede": "American, female", "af_kore": "American, female", "af_sarah": "American, female", "af_nova": "American, female",
    "af_sky": "American, female", "af_alloy": "American, female", "af_jessica": "American, female", "af_river": "American, female",
    "am_michael": "American, male, calm", "am_fenrir": "American, male, deep", "am_puck": "American, male, lively",
    "am_echo": "American, male", "am_eric": "American, male", "am_liam": "American, male", "am_onyx": "American, male",
    "am_adam": "American, male", "am_santa": "American, male, jolly", "bf_emma": "British, female, clear", "bf_isabella": "British, female",
    "bf_alice": "British, female", "bf_lily": "British, female", "bm_george": "British, male, classic",
    "bm_fable": "British, male, storyteller", "bm_lewis": "British, male", "bm_daniel": "British, male",
}

# Pauses, in seconds
GAP_SENTENCE, GAP_PARAGRAPH, GAP_BEFORE_HEADING, GAP_AFTER_HEADING = 0.12, 0.45, 1.0, 0.7


# ----------------------------------------------------------------------------- helpers
def log(msg: str) -> None:
    print(msg, flush=True)


def memory_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3


def fmt_dur(s: float) -> str:
    s = int(round(s))
    h, m = divmod(s // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s % 60:02d} s"


def download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"Downloading {dest.name} (one time only)...")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            if total:
                print(f"\r  {got / 1e6:6.0f} of {total / 1e6:.0f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def parse_pages(spec: str | None, n: int) -> set[int]:
    if not spec:
        return set(range(n))
    keep = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        lo = int(a) if a else 1
        hi = int(b) if b else (lo if not _ else n)
        keep.update(range(max(1, lo) - 1, min(n, hi)))
    return keep


# ----------------------------------------------------------------------------- PDF -> lines
# A line is [text, x, y_baseline_from_top, font_size, width]
def extract(pdf_path: Path, pages: str | None):
    import pymupdf

    doc = pymupdf.open(pdf_path)
    if doc.needs_pass:
        sys.exit("This PDF is protected with a password.")
    keep = parse_pages(pages, doc.page_count)
    raw, chars = [], 0
    for n, page in enumerate(doc):
        if n not in keep:
            continue
        d = page.get_text("dict")
        lines = []
        for block in d["blocks"]:
            if block.get("type") != 0:
                continue
            for ln in block["lines"]:
                dx, dy = ln["dir"]
                if abs(dy) > 0.3 * abs(dx):  # rotated or vertical text
                    continue
                spans = [s for s in ln["spans"] if s["text"]]
                if not spans:
                    continue
                main = max(spans, key=lambda s: len(s["text"].strip()))
                size = main["size"]
                text = ""
                for s in spans:
                    # drop raised footnote markers such as ¹ or 12 printed small above the line
                    if (s["flags"] & 1 or s["size"] < size * 0.8 and s["origin"][1] < main["origin"][1] - s["size"] * 0.15) \
                            and re.fullmatch(r"[\d*†‡§,\s]+", s["text"]):
                        continue
                    text += s["text"]
                text = re.sub(r"\s+", " ", text).strip()
                if text:
                    x0, _, x1, _ = ln["bbox"]
                    lines.append([text, round(x0), round(main["origin"][1], 1), round(size, 1), round(x1 - x0)])
                    chars += len(text)
        raw.append({"n": n, "w": page.rect.width, "h": page.rect.height, "l": lines})
    meta = doc.metadata or {}
    cover = None
    try:
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2))
        cover = pix.tobytes("jpeg")
    except Exception:
        pass
    doc.close()
    if chars < max(1, len(raw)) * 25:
        sys.exit("No text found. This PDF looks like scanned pages (pictures of text). Run it through OCR first.")
    return raw, meta, cover


# ----------------------------------------------------------------------------- smart clean-up
LIG = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
ROMAN = r"(?=[ivxlcdm])m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})"
PN = re.compile(r"^[\s\-–—•|·\[(]*(?:page|pg\.?|p\.)?\s*(?:\d{1,4}|" + ROMAN + r")(?:\s*(?:of|/)\s*\d{1,4})?[\s\-–—•|·\])]*$", re.I)


def fix(t: str) -> str:
    t = "".join(LIG.get(c, c) for c in t)
    t = t.replace("\u00ad", "")
    t = re.sub(r"[\u200b-\u200d\ufeff]", "", t)
    t = re.sub(r"[\u00a0\u2000-\u200a]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def key_of(t: str) -> str:
    return re.sub(r"[^a-z#]+", " ", re.sub(r"\d+", "#", t.lower())).strip()


NUMWORD = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
           r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?")
NUM = rf"(?:\d+|[ivxlcdm]+|{NUMWORD})"
LABEL = re.compile(rf"(?:chapter|part|book|section|act)\s+{NUM}\.?|{NUM}\.?", re.I)  # "CHAPTER ONE", "Part 2", "IV."
MAJOR = re.compile(rf"^(?:(?:part|chapter|book|section)\s+{NUM}\b|(?:prologue|preface|foreword|introduction|epilogue|afterword|"
                   r"conclusion|appendix|acknowledg|notes\b|endnotes|contents|table of contents|index\b|about the author|"
                   r"how to read|a note\b|bibliography|references\b|glossary|further reading))", re.I)
SKIP_ALWAYS = re.compile(r"^(?:contents|table of contents|index)\b", re.I)
SKIP_NOTES = re.compile(r"^(?:notes|endnotes|bibliography|references|works cited|sources)\b", re.I)


def ends_sentence(t: str) -> bool:
    return bool(re.search(r"[.!?:;\"”’)\]]$", t))


def clean(raw, o):
    N = len(raw)
    rep = Counter()
    hist = Counter()
    for pg in raw:
        for L in pg["l"]:
            hist[round(L[3] * 2) / 2] += len(L[0])
    body = hist.most_common(1)[0][0] if hist else 10

    # running headers/footers: the top or bottom lines that repeat on nearby pages
    cand = []
    for pg in raw:
        order = sorted(range(len(pg["l"])), key=lambda i: pg["l"][i][2])
        cand.append({"top": [i for i in order[:3] if pg["l"][i][2] < pg["h"] * 0.15],
                     "bot": [i for i in order[-3:] if pg["l"][i][2] > pg["h"] * 0.85]})
    keys = [{z: {key_of(pg["l"][i][0]) for i in cand[n][z]} for z in ("top", "bot")} for n, pg in enumerate(raw)]
    glob = {z: Counter(k for ks in keys for k in ks[z]) for z in ("top", "bot")}
    drop = [set() for _ in raw]
    for n, pg in enumerate(raw):
        for z in ("top", "bot"):
            for i in cand[n][z]:
                t = pg["l"][i][0].strip()
                if PN.match(t):
                    if o.page_numbers:
                        drop[n].add(i)
                        rep["page numbers"] += 1
                    continue
                if not o.headers or N < 3:
                    continue
                k = key_of(t)
                if len(re.sub(r"[^a-z]", "", k)) < 3:
                    continue
                near = sum(1 for m in range(max(0, n - 6), min(N, n + 7)) if m != n and k in keys[m][z])
                if near >= 2 or glob[z][k] >= max(3, N * 0.2):
                    drop[n].add(i)
                    rep["header and footer lines"] += 1

    seen = set()
    for pg in raw:
        for L in pg["l"]:
            seen.update(re.findall(r"[a-z]+(?:-[a-z]+)*", L[0].lower()))

    def join_hyphen(a: str, b: str) -> str:
        w1 = (re.search(r"([A-Za-z]+)-$", a) or [None, ""])[1].lower()
        w2 = (re.match(r"[A-Za-z]+", b) or [""])[0].lower()
        if f"{w1}-{w2}" in seen and f"{w1}{w2}" not in seen:
            return a + b
        return a[:-1] + b

    blocks, cur = [], None
    for n, pg in enumerate(raw):
        L = [x for i, x in enumerate(pg["l"]) if i not in drop[n]]
        if o.footnotes and len(L) > 3:  # a run of small text at the bottom that starts with a marker
            order = sorted(range(len(L)), key=lambda i: L[i][2])
            small = []
            for j in reversed(order):
                x = L[j]
                if x[3] <= body * 0.88 and x[2] > pg["h"] * 0.5:
                    small.append(j)
                else:
                    break
            if small and len(small) < len(L) * 0.6 and any(re.match(r"\s*[\d*†‡§¹²³⁴⁵⁶⁷⁸⁹]", L[i][0]) for i in small):
                rep["footnote lines"] += len(small)
                s = set(small)
                L = [x for i, x in enumerate(L) if i not in s]
        bl = [x for x in L if abs(x[3] - body) <= body * 0.15]
        dys = [L[i][2] - L[i - 1][2] for i in range(1, len(L)) if 0 < L[i][2] - L[i - 1][2] < body * 3]
        lh = statistics.median(dys) if dys else body * 1.3
        left = Counter(round(x[1] / 2) * 2 for x in bl).most_common(1)[0][0] if bl else 0
        widths = sorted(x[4] for x in bl)
        full = widths[min(len(widths) - 1, int(len(widths) * 0.9))] if widths else pg["w"] * 0.6
        prev, cap = None, ""
        for x in L:
            t = fix(x[0])
            if re.fullmatch(r"[A-Z]", t) and x[3] >= body * 1.8:  # decorative drop cap
                cap = t
                continue
            if cap:
                t, cap = cap + t, ""
            if o.citations:
                t = re.sub(r"\s?\[\d+(?:\s*[,–-]\s*\d+)*\]", "", t)
            t = re.sub(r"(?:\s?\.){4,}\s*[\divxlc]*\s*$", "", t, flags=re.I).strip()  # contents dot leaders
            if not t:
                continue
            if x[3] >= body * 1.18 and len(t) < 140 and re.search(r"[A-Za-z]", t):
                dy = x[2] - prev[2] if prev else 0
                same_line = prev is not None and abs(dy) < x[3] * 0.3
                label = cur is not None and cur["k"] == "h" and LABEL.fullmatch(cur["x"])
                if cur and cur["k"] == "h" and prev and prev[3] >= body * 1.18 and cur["p"] == pg["n"] and \
                        (same_line or 0 < dy < x[3] * (6 if label else 2.2)):
                    # "Chapter I" + "Down the Rabbit-Hole" -> "Chapter I: Down the Rabbit-Hole";
                    # words of one heading line, or a heading broken over two lines, are joined back
                    sep = "" if cur["x"].endswith("-") and not same_line else (": " if label and not same_line else " ")
                    cur["x"] += sep + t
                else:
                    cur = {"k": "h", "p": pg["n"], "x": t}
                    blocks.append(cur)
                prev = x
                continue
            new = not cur or cur["k"] != "p"
            if not new:
                if prev is None:
                    new = ends_sentence(cur["x"]) and bool(re.match(r"[A-Z\"“‘'(\d]", t))
                else:
                    dy = x[2] - prev[2]
                    if dy > lh * 1.5:
                        new = True
                    elif dy < -lh:
                        new = ends_sentence(cur["x"])
                    elif left + body * 0.8 < x[1] < left + body * 5 and ends_sentence(cur["x"]):
                        new = True
                    elif prev[4] < full * 0.7 and ends_sentence(cur["x"]):
                        new = True
            if new:
                cur = {"k": "p", "p": pg["n"], "x": t}
                blocks.append(cur)
            elif re.search(r"[a-z]-$", cur["x"]) and re.match(r"[a-z]", t) or re.search(r"[A-Z]-$", cur["x"]) and re.match(r"[A-Z]{2}", t):
                cur["x"] = join_hyphen(cur["x"], t)
            else:
                cur["x"] += " " + t
            prev = x
    return [b for b in blocks if re.search(r"[A-Za-z0-9]", b["x"])], rep


def chapters_of(blocks, raw, o=None, min_chars=1200):
    """Group blocks into chapters at headings; tiny sections merge into the next one.

    If the book labels its chapters and parts ("CHAPTER ONE", "Part 2", "Introduction", ...),
    only those start a chapter and smaller section headings stay inside it."""
    heads = [b for b in blocks if b["k"] == "h"]
    if sum(1 for b in heads if MAJOR.match(b["x"])) >= 3:
        for b in heads:
            b["major"] = bool(MAJOR.match(b["x"]))
    else:
        for b in heads:
            b["major"] = True
    if not any(b["k"] == "h" for b in blocks):  # no headings: chapters of 10 pages
        out = defaultdict(list)
        for b in blocks:
            out[b["p"] // 10].append(b)
        return [{"title": f"Pages {k * 10 + 1} to {k * 10 + 10}", "blocks": v} for k, v in sorted(out.items())]
    secs, cur = [], {"title": "Opening", "blocks": []}
    for b in blocks:
        if b["k"] == "h" and b.get("major"):
            if cur["blocks"]:
                secs.append(cur)
            cur = {"title": b["x"], "blocks": [b]}
        else:
            cur["blocks"].append(b)
    secs.append(cur)
    merged = []
    for s in secs:
        if merged and sum(len(b["x"]) for b in merged[-1]["blocks"] if b["k"] == "p") < min_chars:
            merged[-1]["blocks"] += s["blocks"]
            first_page_only = all(b["k"] == "h" for b in merged[-1]["blocks"][:-len(s["blocks"])]) \
                and merged[-1]["blocks"][0]["p"] != s["blocks"][0]["p"]
            if merged[-1]["title"] == "Opening" or first_page_only:  # e.g. a title page before chapter 1
                merged[-1]["title"] = s["title"]
            elif all(b["k"] == "h" for b in merged[-1]["blocks"][:-len(s["blocks"])]):
                merged[-1]["title"] = f'{merged[-1]["title"]}: {s["title"]}'
        else:
            merged.append(s)
    out = []
    for s in merged:
        s["title"] = s["title"][:120]
        if SKIP_ALWAYS.match(s["title"]) or (o is None or o.footnotes) and SKIP_NOTES.match(s["title"]):
            continue  # nobody wants the table of contents, the index or the endnotes read aloud
        out.append(s)
    for s in out:
        for b in s["blocks"]:
            b.pop("major", None)
    return out or merged


# ----------------------------------------------------------------------------- text for speech
def _year(m):
    s = m.group(0)
    y = int(s[:4])
    if y < 1100 or y % 1000 < 10:
        return s
    tail = "s" if s.endswith("s") else ""
    a, b = s[:2], int(s[2:4])
    if 100 <= y % 1000 <= 999 and b == 0:
        return f"{a} hundred{tail}"
    if 100 <= y % 1000 <= 999 and b < 10:
        return f"{a} oh {b}{tail}"
    return f"{a} {b}{tail}"


def _money(m):
    s = m.group(0)
    unit = "dollar" if s[0] == "$" else "pound"
    v = s[1:]
    if "." not in v:
        return f"{v} {unit}{'' if v == '1' else 's'}"
    a, c = v.split(".")
    cents = int(c.ljust(2, "0")[:2])
    sub = ("cent" if cents == 1 else "cents") if s[0] == "$" else ("penny" if cents == 1 else "pence")
    return f"{a} {unit}{'' if a == '1' else 's'} and {cents} {sub}"


def speakable(t: str) -> str:
    t = t.replace("’", "'").replace("‘", "'")
    t = re.sub(r"\bD[Rr]\.(?= [A-Z])", "Doctor", t)
    t = re.sub(r"\b(?:Mr\.|MR\.(?= [A-Z]))", "Mister", t)
    t = re.sub(r"\b(?:Mrs\.|MRS\.(?= [A-Z]))", "Missus", t)
    t = re.sub(r"\b(?:Ms\.|MS\.(?= [A-Z]))", "Miss", t)
    t = re.sub(r"\b(?:St\.)(?= [A-Z])", "Saint", t)
    t = re.sub(r"\be\.g\.", "for example", t)
    t = re.sub(r"\bi\.e\.", "that is", t)
    t = re.sub(r"\betc\.(?! [A-Z])", "etc", t, flags=re.I)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"[$£]\d+(?:\.\d\d?)?\b", _money, t)
    t = re.sub(r"\b(?:1[1-9]|20)\d\ds?\b", _year, t)
    t = re.sub(r"(?<=\d)\s?[-–]\s?(?=\d)", " to ", t)
    t = re.sub(r"(?<=\d)%", " percent", t)
    t = re.sub(r"https?://\S+", "link", t)
    return re.sub(r"\s+", " ", t).strip()


SENT = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][\"”’)\]]))\s+(?=[\"“‘(\[]?[A-Z0-9])")


def sentences(text: str, limit: int = 300):
    """Sentences as shown on screen; very long ones are cut at a comma, semicolon or space."""
    out = []
    for s in SENT.split(text):
        s = s.strip()
        while len(s) > limit:
            cut = max(s.rfind(sep, 0, limit) for sep in ("; ", ": ", ", ", " — "))
            cut = cut + 1 if cut > 80 else s.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            out.append(s[:cut].strip())
            s = s[cut:].strip()
        if s:
            out.append(s)
    return [x for x in out if re.search(r"[A-Za-z0-9]", x)]


def groups(sents, limit: int = 360):
    """Join neighbouring sentences into pieces of up to ~limit characters: fewer model calls is faster."""
    out, buf, n = [], [], 0
    for s in sents:
        if buf and n + 1 + len(s) > limit:
            out.append(buf)
            buf, n = [], 0
        buf.append(s)
        n += len(s) + 1
    if buf:
        out.append(buf)
    return out


# ----------------------------------------------------------------------------- audio
def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def aac_encoder(ffmpeg: str) -> str:
    out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "aac_at" if " aac_at " in out else "aac"  # Apple's encoder sounds better when available


def silence(sec: float) -> np.ndarray:
    return np.zeros(int(SR * sec), dtype=np.float32)


def trim(a: np.ndarray, sr: int) -> np.ndarray:
    """Cut near-silence at both ends, keeping a short natural pad."""
    loud = np.flatnonzero(np.abs(a) > 0.004)
    if not len(loud):
        return a[:0]
    pad = int(sr * 0.04)
    return a[max(0, loud[0] - pad): loud[-1] + pad]


# ----------------------------------------------------------------------------- voice engines
REF_TEXT = ("The old house stood at the end of a quiet lane, where the morning light came slowly through the trees. "
            "Inside, everything was calm, and the only sound was the steady ticking of a clock in the hall.")


def one_by_one(engine, texts):
    for i, t in enumerate(texts):
        try:
            yield i, engine.say(t), None
        except Exception as e:  # never stop the whole book for one odd sentence
            yield i, None, e


class KokoroEngine:
    name = "kokoro"

    def __init__(self, voice: str, speed: float):
        model, voices = CACHE / "kokoro-v1.0.onnx", CACHE / "voices-v1.0.bin"
        download(MODEL_URL, model)
        download(VOICES_URL, voices)
        from kokoro_onnx import Kokoro

        self.tts = Kokoro(str(model), str(voices))
        self.voice, self.speed = voice, speed
        self.lang = "en-gb" if voice.startswith("b") else "en-us"
        self.sr = 24000
        self.label = f"Kokoro ({voice})"
        self.batch = 1

    def say(self, text: str) -> np.ndarray:
        samples, _ = self.tts.create(speakable(text), voice=self.voice, speed=self.speed, lang=self.lang)
        return samples.astype(np.float32)

    def say_many(self, texts):
        """Yields (index, sound, error) for every text."""
        yield from one_by_one(self, texts)


class FishEngine:
    """Fish Audio S2 Pro on Apple Silicon (MLX), cloning one narrator voice for the whole book."""
    name = "fish"

    def __init__(self, voice: str, ref_audio: Path | None, ref_text: str | None, work: Path, batch: int = 1):
        try:
            import mlx_speech
        except ImportError:
            sys.exit("The fish engine needs a Mac with Apple Silicon (M1 or later). Use --engine kokoro here.")
        if ref_audio:
            if not ref_text:
                sys.exit("--ref-audio needs --ref-text: the exact words spoken in the recording.")
            ref, text = ref_audio, ref_text
            self.label = f"Fish S2 Pro (voice from {ref_audio.name})"
        else:  # make a short reference recording with the chosen Kokoro voice
            ref, text = work / f"voice-ref-{voice}.wav", REF_TEXT
            if not ref.exists():
                import soundfile as sf

                k = KokoroEngine(voice, 1.0)
                sf.write(str(ref), trim(k.say(REF_TEXT), k.sr), k.sr, subtype="PCM_16")
            self.label = f"Fish S2 Pro ({voice} style)"
        log("Loading Fish Audio S2 Pro (the first run downloads about 5 GB) ...")
        self.model = mlx_speech.tts.load("fish-s2-pro")
        self.ref = self.model.prepare_reference(str(ref), reference_text=text)
        self.sr = self.model.generate("Ready.", reference_audio=self.ref, max_new_tokens=256).sample_rate
        self.ref_id = hashlib.sha1(Path(ref).read_bytes() + text.encode()).hexdigest()[:8]
        self.batch = batch

    def _once(self, text: str) -> np.ndarray:
        out = self.model.generate(text, reference_audio=self.ref, max_new_tokens=2048)
        return trim(np.asarray(out.waveform, dtype=np.float32).reshape(-1), self.sr)

    @staticmethod
    def plain(text: str) -> str:
        """Fish reads [words in brackets] as stage directions, so use plain punctuation."""
        return re.sub(r"\s*\[([^\]]*)\]", r", \1,", speakable(text))

    @staticmethod
    def expected(t: str) -> float:
        return len(t) / 15.0  # about 15 characters a second

    @staticmethod
    def sounds_right(dur: float, expect: float) -> bool:
        """A large model can now and then ramble or cut off."""
        return 0.45 * expect <= dur <= 2.2 * expect + 1

    def say(self, text: str) -> np.ndarray:
        t = self.plain(text)
        expect, best = self.expected(t), None
        for _ in range(3):
            a = self._once(t)
            dur = len(a) / self.sr
            if best is None or abs(dur - expect) < abs(len(best) / self.sr - expect):
                best = a
            if self.sounds_right(dur, expect):
                break
        return best

    def say_many(self, texts):
        """Yields (index, sound, error) for every text; with a batch, in the order they finish."""
        if self.batch <= 1:
            yield from one_by_one(self, texts)
            return
        speaker = BatchFish(self)
        plain = [self.plain(t) for t in texts]
        expect = [self.expected(t) for t in plain]
        job = lambda i: (i, plain[i], int((2.2 * expect[i] + 1) * speaker.fps) + 20)  # stops rambling early
        jobs, tries, best = deque(job(i) for i in range(len(texts))), Counter(), {}
        for i, codes, error in speaker.codes(jobs, self.batch):
            tries[i] += 1
            a = np.zeros(0, np.float32)
            if codes.shape[1]:
                a = trim(np.asarray(self.model._runtime.codec.decode(speaker.mx.array(codes)), dtype=np.float32).reshape(-1), self.sr)
            dur = len(a) / self.sr
            if i not in best or abs(dur - expect[i]) < abs(len(best[i]) / self.sr - expect[i]):
                best[i] = a
            if error is None and tries[i] < 3 and not self.sounds_right(dur, expect[i]):
                jobs.appendleft(job(i))  # speak it again, before anything new
                continue
            a = best.pop(i)
            yield i, (a if len(a) else None), (None if len(a) else error or "no sound")


class BatchFish:
    """Speak many passages together on one copy of Fish S2 Pro.

    For every slice of sound the Mac has to read the whole 5 GB model from memory. Alone, one passage
    pays for that read; in a batch, all passages share it. When a passage ends, the next one takes its
    place, so the batch stays full until the text runs out.

    Each passage keeps its own positions and its own mask, so it never sees its neighbours: the result
    is the same as speaking it alone.
    """

    def __init__(self, engine: FishEngine):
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
        """jobs: a deque of (key, text, most slices allowed), which may be added to while this runs.
        Yields (key, codes, error) as passages finish."""
        mx, gen, rt = self.mx, self.gen, self.rt
        nq = rt.config.audio_decoder_config.num_codebooks
        fast = rt._compiled_fast_forward()
        merges = 0
        rows, cache, valid, hidden = [], None, None, None  # rows: one dict per passage being spoken
        while True:
            # 1. drop finished passages and start new ones in their place
            keep = [r for r, row in enumerate(rows) if not row["done"]]
            fresh, new_rows, hs = [], [], []
            while jobs and len(keep) + len(fresh) < size:
                key, text, cap = jobs.popleft()
                try:
                    prompt = rt._build_generation_prompt(text, reference_text=self.ref.reference_text,
                                                         reference_codes=self.ref.reference_codes)
                except Exception as e:  # never stop the whole book for one odd sentence
                    yield key, np.zeros((nq, 0), np.int32), e
                    continue
                c, fw = rt._prefill(prompt, 1)
                pair, h = rt._sample_semantic_pair(fw), fw.hidden_states[:, -1:, :]
                mx.eval(pair, h)
                fresh.append(c)
                hs.append(h)
                new_rows.append({"key": key, "cap": cap, "pos": c.offset, "pick": pair.tolist(),
                                 "recent": [], "out": [], "done": False})
            if not keep and not fresh:
                if jobs:
                    continue
                return
            if fresh or len(keep) < len(rows):
                hidden = mx.concatenate(([hidden[mx.array(keep)]] if keep else []) + hs, axis=0)
                mx.eval(hidden)
                cache, valid = self._merge(cache, valid, keep, fresh)
                rows = [rows[r] for r in keep] + new_rows
                merges += 1
                if merges % 20 == 0:
                    mx.clear_cache()  # hand unused memory back during a long book

            # 2. choose the next slice for every passage (same rules as the library)
            for row in rows:
                main, fallback = row["pick"]
                row["token"] = t = fallback if main in row["recent"] else main
                if t in rt._stop_ids or len(row["out"]) >= row["cap"]:
                    row["done"] = True
            if any(row["done"] for row in rows):
                for row in rows:
                    if row["done"]:
                        yield row["key"], (np.stack(row["out"], axis=1) if row["out"] else np.zeros((nq, 0), np.int32)), None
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn a PDF book into an .m4b audiobook with the Kokoro voice.")
    ap.add_argument("pdf", nargs="?", type=Path)
    ap.add_argument("--engine", choices=["kokoro", "fish"], default="kokoro",
                    help="kokoro: fast (default). fish: Fish Audio S2 Pro, more natural, much slower, Apple Silicon only")
    ap.add_argument("--voice", default="af_heart", help="voice name, see --list-voices (default af_heart)")
    ap.add_argument("--batch", type=int, metavar="N",
                    help="fish engine: how many passages to speak together, for example 8 or 16. More is faster but needs more "
                         "memory (8: about 10 GB, 16: about 11 GB). Default: 16 on a Mac with 24 GB or more, otherwise 8. "
                         "1 speaks one at a time")
    ap.add_argument("--ref-audio", type=Path, help="fish engine: a 10 to 20 second recording of the narrator voice you want")
    ap.add_argument("--ref-text", help="fish engine: the exact words spoken in --ref-audio")
    ap.add_argument("--speed", type=float, default=1.0, help="0.5 to 2.0 (default 1.0; Apple Books can also change speed)")
    ap.add_argument("--out", type=Path, help="output file (default: next to the PDF, .m4b)")
    ap.add_argument("--pages", help='only these pages, e.g. "7-312" to skip front matter and the index')
    ap.add_argument("--text-only", action="store_true", help="write the cleaned text to a .txt file and stop")
    ap.add_argument("--preview", action="store_true", help="make a short sample (first ~3 minutes)")
    ap.add_argument("--bitrate", default="64k", help="AAC bitrate (default 64k, about 29 MB per hour)")
    ap.add_argument("--keep-headers", action="store_true", help="do not remove running headers and footers")
    ap.add_argument("--keep-page-numbers", action="store_true")
    ap.add_argument("--keep-footnotes", action="store_true")
    ap.add_argument("--keep-citations", action="store_true", help="read marks such as [12]")
    ap.add_argument("--list-voices", action="store_true")
    a = ap.parse_args()

    if a.list_voices:
        for k, v in VOICES.items():
            print(f"  {k:12s} {v}")
        return
    if not a.pdf:
        ap.error("give the PDF file")
    if not a.pdf.exists():
        sys.exit(f"File not found: {a.pdf}")
    if a.voice not in VOICES:
        sys.exit(f"Unknown voice {a.voice}. Use --list-voices.")
    if a.batch is not None and not 1 <= a.batch <= 64:
        sys.exit("--batch must be between 1 and 64.")
    if a.batch and a.engine != "fish":
        log("Note: --batch only applies to --engine fish, so it is ignored.")
    o = argparse.Namespace(headers=not a.keep_headers, page_numbers=not a.keep_page_numbers,
                           footnotes=not a.keep_footnotes, citations=not a.keep_citations)

    # 1. read and clean
    log(f"Reading {a.pdf.name} ...")
    raw, meta, cover = extract(a.pdf, a.pages)
    blocks, rep = clean(raw, o)
    chaps = chapters_of(blocks, raw, o)
    title = (meta.get("title") or "").strip()
    if len(title) < 3 or re.search(r"^(untitled|microsoft)|\.(docx?|pdf|indd)$", title, re.I):
        title = a.pdf.stem.replace("_", " ")
    author = (meta.get("author") or "").strip()
    if not author or author.lower() in ("anonymous", "unknown", "user", "admin"):
        author = "Unknown author"
    total_chars = sum(len(b["x"]) for c in chaps for b in c["blocks"])
    removed = ", ".join(f"{v} {k}" for k, v in rep.items()) or "nothing"
    log(f"  {len(raw)} pages, {len(chaps)} chapters, {total_chars:,} characters "
        f"(about {fmt_dur(total_chars / 15 / a.speed)} of audio). Removed: {removed}.")

    stem = a.out.with_suffix("") if a.out else a.pdf.with_suffix("")
    if a.text_only:
        txt = stem.with_suffix(".txt")
        with open(txt, "w", encoding="utf-8") as f:
            for c in chaps:
                f.write(f"\n\n===== {c['title']} =====\n\n")
                for b in c["blocks"]:
                    f.write(("## " if b["k"] == "h" else "") + b["x"] + "\n\n")
        log(f"Cleaned text written to {txt}")
        return

    if a.preview:
        budget, cut = 2800, []
        for c in chaps:
            keep = []
            for b in c["blocks"]:
                if budget <= 0:
                    break
                keep.append(b)
                budget -= len(b["x"])
            if keep:
                cut.append({"title": c["title"], "blocks": keep})
            if budget <= 0:
                break
        chaps = cut
    out = a.out or (stem.parent / (stem.name + (" (preview)" if a.preview else "") + ".m4b"))

    # 2. voice engine
    work = (stem.parent / f".{stem.name}.audiobook-work").resolve()
    work.mkdir(exist_ok=True)
    global SR
    if a.engine == "fish":
        batch = a.batch or (16 if memory_gb() >= 23 else 8)
        tts = FishEngine(a.voice, a.ref_audio, a.ref_text, work, batch)
        engine_key = ["fish", tts.ref_id]
    else:
        tts = KokoroEngine(a.voice, a.speed)
        engine_key = ["kokoro", a.voice, a.speed]
    SR = tts.sr
    log(f"Voice: {tts.label}" + (f", {tts.batch} passages at a time" if tts.batch > 1 else ""))

    # 3. speak, chapter by chapter (finished chapters are kept if the run stops)
    import soundfile as sf

    todo_chars = sum(len(b["x"]) for c in chaps for b in c["blocks"])
    done_chars, t0, audio_sec = 0, time.time(), 0.0
    recent = deque()  # (time, audio seconds, characters) over the last minute, for the current speed
    durations, timelines = [None] * len(chaps), [None] * len(chaps)

    def files_of(ci):
        sig = hashlib.sha1(json.dumps([chaps[ci]["blocks"], engine_key]).encode()).hexdigest()[:12]
        wav = work / f"ch{ci + 1:04d}-{sig}.wav"
        return wav, wav.with_suffix(".json")

    def write_chapter(ci, plan, sounds):
        """Join a chapter's sounds with pauses, and note when each sentence starts."""
        parts, prev_kind, tl, pos = [], None, [], 0  # pos counts samples in this chapter

        def add(x):
            nonlocal pos
            parts.append(x)
            pos += len(x)

        for b, pieces in plan:
            if b["k"] == "h":
                if prev_kind:
                    add(silence(GAP_BEFORE_HEADING))
            elif prev_kind == "h":
                add(silence(GAP_AFTER_HEADING))
            elif prev_kind:
                add(silence(GAP_PARAGRAPH))
            entry = [b["k"], b["p"] + 1, []]
            for k, (g, n) in enumerate(pieces):
                if k:
                    add(silence(GAP_SENTENCE))
                start = pos
                if sounds[n] is not None:
                    add(sounds[n])
                # share the piece's time among its sentences by their spoken length
                w = [max(1, len(speakable(s))) for s in g]
                span, acc = pos - start, 0
                for s, wi in zip(g, w):
                    entry[2].append([s, round((start + span * acc / sum(w)) * 1000 / SR)])
                    acc += wi
            prev_kind = b["k"]
            if entry[2]:
                tl.append(entry)
        add(silence(1.2))
        data = np.concatenate(parts)
        wav, tl_file = files_of(ci)
        tmp = wav.with_suffix(".part.wav")
        sf.write(str(tmp), data, SR, subtype="PCM_16")
        tmp.rename(wav)
        tl_file.write_text(json.dumps(tl, ensure_ascii=False), encoding="utf-8")
        timelines[ci], durations[ci] = tl, len(data) / SR

    # List every passage still to be spoken. With a batch, passages of the next chapter fill the places
    # that come free at the end of a chapter, so the batch stays full.
    texts, chapter_of, plans, waiting, sounds = [], [], {}, {}, {}
    for ci, c in enumerate(chaps):
        wav, tl_file = files_of(ci)
        if wav.exists() and tl_file.exists():
            durations[ci] = sf.info(str(wav)).duration
            timelines[ci] = json.loads(tl_file.read_text(encoding="utf-8"))
            done_chars += sum(len(b["x"]) for b in c["blocks"])
            continue
        plan = []
        for b in c["blocks"]:
            pieces = []
            for g in groups(sentences(b["x"])):
                pieces.append((g, len(texts)))
                texts.append(" ".join(g))
                chapter_of.append(ci)
            plan.append((b, pieces))
        plans[ci], waiting[ci] = plan, sum(len(p) for _, p in plan)
        if not waiting[ci]:
            write_chapter(ci, plan, sounds)

    finished = sum(d is not None for d in durations)
    for i, samples, error in tts.say_many(texts):
        if samples is None:
            print(f"\n  Skipped a passage the voice could not read ({error}): {texts[i][:60]}...")
        else:
            audio_sec += len(samples) / SR
        sounds[i] = samples
        ci = chapter_of[i]
        waiting[ci] -= 1
        if not waiting[ci]:
            write_chapter(ci, plans.pop(ci), sounds)
            for n in [n for n in sounds if chapter_of[n] == ci]:
                del sounds[n]
            finished += 1
        done_chars += len(texts[i])
        now = time.time()
        el = now - t0
        frac = min(1.0, done_chars / max(1, todo_chars))
        # Speed and time left come from the last minute, so a slow spell (the Mac asleep or busy)
        # does not drag the numbers down for the rest of the run.
        recent.append((now, audio_sec, done_chars))
        while len(recent) > 2 and now - recent[0][0] > 60:
            recent.popleft()
        span = now - recent[0][0]
        if span > 5:
            rt = (audio_sec - recent[0][1]) / span
            cps = (done_chars - recent[0][2]) / span
        else:
            rt, cps = (audio_sec / el if el else 0), (done_chars / el if el else 0)
        eta = (todo_chars - done_chars) / cps if cps > 0 and el > 5 else 0
        print(f"\r  {finished} of {len(chaps)} chapters done  {frac * 100:5.1f}%  {rt:4.1f}x real time  "
              f"{('about ' + fmt_dur(eta) + ' left') if eta else ''}   ", end="", flush=True)
    print()

    # 4. package as .m4b with chapters and cover
    log("Packaging the audiobook ...")
    ffmpeg = find_ffmpeg()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        files = sorted(p for p in work.glob("ch*") if ".part." not in p.name)
        wanted = [files_of(ci)[0] for ci in range(len(chaps))]
        (td / "list.txt").write_text("".join(f"file '{str(p).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n" for p in wanted))
        esc = lambda s: re.sub(r"([=;#\\\n])", r"\\\1", s)
        meta_txt = [";FFMETADATA1", f"title={esc(title)}", f"album={esc(title)}", f"artist={esc(author)}",
                    f"album_artist={esc(author)}", "genre=Audiobook", f"comment=Read by {esc(tts.label)}"]
        # sentence timings for read-along in Kokoro Reader, stored in the file's lyrics tag
        blocks_out, off = [], 0
        for tl, d in zip(timelines, durations):
            for k, p, ss in tl:
                blocks_out.append([k, p, [[s, t + off] for s, t in ss]])
            off += int(round(d * 1000))
        sync = {"kokoroReader": 1, "title": title, "author": author, "voice": a.voice if a.engine == "kokoro" else tts.label, "pages": len(raw),
                "duration": off, "blocks": blocks_out}
        meta_txt.append("lyrics=" + esc(json.dumps(sync, ensure_ascii=False, separators=(",", ":"))))
        start = 0
        for c, d in zip(chaps, durations):
            end = start + int(round(d * 1000))
            meta_txt += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={end}", f"title={esc(c['title'])}"]
            start = end
        (td / "meta.txt").write_text("\n".join(meta_txt) + "\n", encoding="utf-8")
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(td / "list.txt"),
               "-i", str(td / "meta.txt")]
        maps = ["-map", "0:a", "-map_metadata", "1", "-map_chapters", "1"]
        if cover:
            (td / "cover.jpg").write_bytes(cover)
            cmd += ["-i", str(td / "cover.jpg")]
            maps += ["-map", "2:v", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
        cmd += maps + ["-c:a", aac_encoder(ffmpeg), "-b:a", a.bitrate, "-ac", "1", "-movflags", "+faststart", "-f", "mp4", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            sys.exit("ffmpeg failed:\n" + r.stderr[-2000:])
        unused = set(files) - set(wanted) - {w.with_suffix(".json") for w in wanted}
        for p in unused:  # old takes from earlier settings
            p.unlink(missing_ok=True)
    total = sum(durations)
    el = time.time() - t0
    log(f"Done: {out}  ({fmt_dur(total)} of audio, {out.stat().st_size / 1e6:.0f} MB, made in {fmt_dur(el)})")
    if not a.preview:
        shutil.rmtree(work, ignore_errors=True)
    log("Send it to your iPhone with AirDrop; it opens in Apple Books.")


if __name__ == "__main__":
    main()
