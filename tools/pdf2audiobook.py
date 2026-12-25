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
pdf2audiobook: turn a PDF or EPUB book into an audiobook (.m4b with chapters).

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
    uv run pdf2audiobook.py "My Book.epub" --chapters 3-14        # EPUB: leave out the first pages
    uv run pdf2audiobook.py "My Book.epub" --no-pictures          # leave the pictures out
    uv run pdf2audiobook.py --list-voices

An EPUB already holds clean text with real chapters, so prefer it when you have both. Contents lists, indexes
and notes are left out. Books with copy protection (DRM) cannot be read.

Pictures are kept: they show at their place in the text when you play the file in Kokoro Reader. Nothing in them
is read aloud, and other players ignore them. In a PDF the figures have to be found on the page, so now and then
one is missed. Use --no-pictures to leave them all out.

For a PDF, the clean-up removes running headers and footers, page numbers, footnotes and citation marks,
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
import zipfile
from collections import Counter, defaultdict, deque
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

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
def extract(pdf_path: Path, pages: str | None, pics):
    import pymupdf

    doc = pymupdf.open(pdf_path)
    if doc.needs_pass:
        sys.exit("This PDF is protected with a password.")
    keep = parse_pages(pages, doc.page_count)
    raw, chars, scans = [], 0, 0
    try:
        read_marks = marks_reader()
    except Exception as e:  # a PyMuPDF version with other inner parts
        log(f"  Note: figures cannot be found with this version of PyMuPDF ({e}).")
        read_marks = None
    for n, page in enumerate(doc):
        if n not in keep:
            continue
        d = page.get_text("dict")
        lines, side, before = [], [], chars
        for block in d["blocks"]:
            if block.get("type") != 0:
                continue
            for ln in block["lines"]:
                dx, dy = ln["dir"]
                if abs(dy) > 0.3 * abs(dx):  # rotated or vertical text, such as the name of a chart's axis
                    side.append(tuple(ln["bbox"]))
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
        W, H, marks = page.rect.width, page.rect.height, []
        if read_marks and scans < 5:  # after five scanned pages in a row the rest is scanned too, and the pages themselves are the pictures
            try:
                marks = read_marks(page)
            except Exception as e:
                log(f"  Note: the figures on page {n + 1} could not be read ({e}).")
            scan = chars - before > 200 and any(m[4] == IMAGE and m[2] - m[0] > W * 0.85 and m[3] - m[1] > H * 0.85 for m in marks)
            scans = scans + 1 if scan else 0
        raw.append({"n": n, "w": W, "h": H, "l": lines, "m": marks, "r": side})
    meta = doc.metadata or {}
    cover = None
    try:
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2))
        cover = pix.tobytes("jpeg")
    except Exception:
        pass
    if chars < max(1, len(raw)) * 25:
        sys.exit("No text found. This PDF looks like scanned pages (pictures of text). Run it through OCR first.")
    find_figures(raw)
    for pg in raw:
        keep = []
        for b in pg["i"] if pics else []:
            try:
                k = pics.figure(doc[pg["n"]], b)
            except Exception as e:
                log(f"  Note: a picture on page {pg['n'] + 1} could not be kept ({e}).")
                k = -1
            if k >= 0:
                keep.append([*b, k])
        pg["i"] = keep
    doc.close()
    return raw, meta, cover


# ----------------------------------------------------------------------------- figures in a PDF
# A PDF does not say what is a figure, so the photos, drawings and charts are found from what is painted on the page.
# Left out: page backgrounds, repeated logos, ornaments, tables and boxes around text. index.html has the same
# rules in JavaScript; keep the two in step.
STRAIGHT, CURVED, IMAGE, CELL = 0, 1, 2, 4  # kinds of mark, and the grid size in points
CAPTION = re.compile(r"(?:figure|fig\.?|chart|diagram|graph|map|photo(?:graph)?|plate|illustration|exhibit)\s*[\divxlc]", re.I)
TABLECAP = re.compile(r"table\s*[\divxlc]", re.I)


def marks_reader():
    """Returns a function: page -> everything painted on it, as [x0, y0, x1, y1, kind, count] in points from the top left."""
    import pymupdf
    from pymupdf import mupdf as M

    class Shape(M.FzPathWalker2):
        """Does a path have curves or slanted lines?"""

        def __init__(self):
            super().__init__()
            self.use_virtual_moveto()
            self.use_virtual_lineto()
            self.use_virtual_curveto()

        def look(self, path, m):
            self.m, self.at, self.curved = m, None, False
            M.fz_walk_path(M.FzPath(M.ll_fz_keep_path(path)), self, self.m_internal)
            return CURVED if self.curved else STRAIGHT

        def go(self, x, y):
            return x * self.m.a + y * self.m.c, x * self.m.b + y * self.m.d

        def moveto(self, ctx, x, y):
            self.at = self.go(x, y)

        def lineto(self, ctx, x, y):
            p = self.go(x, y)
            if self.at and abs(p[0] - self.at[0]) > 1 and abs(p[1] - self.at[1]) > 1:
                self.curved = True
            self.at = p

        def curveto(self, ctx, *a):
            self.curved = True

    class Painted(M.FzDevice2):
        def __init__(self, box):
            super().__init__()
            self.clip, self.out, self.shape = [box], {}, Shape()
            for n in ("fill_path stroke_path clip_path clip_stroke_path clip_image_mask clip_text clip_stroke_text pop_clip "
                      "fill_image fill_image_mask fill_shade").split():
                getattr(self, "use_virtual_" + n)()

        def cut(self, b):
            c = self.clip[-1]
            return max(b[0], c[0]), max(b[1], c[1]), min(b[2], c[2]), min(b[3], c[3])

        def add(self, b, kind):
            b = self.cut(b)
            if b[2] < b[0] or b[3] < b[1]:
                return
            if kind == IMAGE and (b[2] - b[0] < 4 or b[3] - b[1] < 4):
                kind = STRAIGHT  # a rule made of a stretched picture
            k = (*(int(v / CELL) for v in b), kind)
            o = self.out.get(k)
            if o:
                o[:] = [min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3]), kind, o[5] + 1]
            else:
                self.out[k] = [*b, kind, 1]

        @staticmethod
        def bounds(path, m):
            r = M.ll_fz_bound_path(path, None, m)
            return r.x0, r.y0, r.x1, r.y1

        @staticmethod
        def unit(m):
            x, y = (m.e, m.e + m.a, m.e + m.c, m.e + m.a + m.c), (m.f, m.f + m.b, m.f + m.d, m.f + m.b + m.d)
            return min(x), min(y), max(x), max(y)

        @staticmethod
        def white(cs, color, alpha):
            if alpha == 0:
                return True
            v = [M.floats_getitem(color, i) for i in range(cs.n)] if cs else []
            return bool(v) and (all(x < 0.02 for x in v) if len(v) == 4 else len(v) in (1, 3) and all(x >= 0.98 for x in v))

        def fill_path(self, ctx, path, even_odd, m, cs, color, alpha, params):
            if not self.white(cs, color, alpha):
                self.add(self.bounds(path, m), self.shape.look(path, m))

        def stroke_path(self, ctx, path, stroke, m, cs, color, alpha, params):
            if not self.white(cs, color, alpha):
                self.add(self.bounds(path, m), self.shape.look(path, m))

        def clip_path(self, ctx, path, even_odd, m, scissor):
            self.clip.append(self.cut(self.bounds(path, m)))

        def clip_stroke_path(self, ctx, path, stroke, m, scissor):
            self.clip.append(self.cut(self.bounds(path, m)))

        def clip_image_mask(self, ctx, image, m, scissor):
            self.clip.append(self.cut(self.unit(m)))

        def clip_text(self, ctx, text, m, scissor):
            self.clip.append(self.clip[-1])

        def clip_stroke_text(self, ctx, text, stroke, m, scissor):
            self.clip.append(self.clip[-1])

        def pop_clip(self, ctx):
            if len(self.clip) > 1:
                self.clip.pop()

        def fill_image(self, ctx, image, m, alpha, params):
            self.add(self.unit(m), IMAGE)

        def fill_image_mask(self, ctx, image, m, cs, color, alpha, params):
            self.add(self.unit(m), IMAGE)

        def fill_shade(self, ctx, shade, m, alpha, params):
            self.add(self.clip[-1], CURVED)

    def read(page):
        device = Painted((0, 0, page.rect.width, page.rect.height))
        M.fz_run_page_contents(page.this if isinstance(page.this, M.FzPage) else page.this.super(), device, M.FzMatrix(), M.FzCookie())
        M.fz_close_device(device)
        return [[round(v, 1) for v in m[:4]] + m[4:] for m in device.out.values()]

    return read


def clusters(marks):
    """Marks that touch, or nearly touch, belong together."""
    own, up = {}, list(range(len(marks)))

    def top(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i

    for i, m in enumerate(marks):
        for y in range(int(m[1] // CELL), int(m[3] // CELL) + 1):
            for x in range(int(m[0] // CELL), int(m[2] // CELL) + 1):
                o = own.setdefault((x, y), i)
                if o != i:
                    up[top(o)] = top(i)
    for (x, y), i in own.items():
        for d in ((1, 0), (-1, 1), (0, 1), (1, 1)):
            o = own.get((x + d[0], y + d[1]))
            if o is not None:
                up[top(o)] = top(i)
    by = {}
    for i, m in enumerate(marks):
        by.setdefault(top(i), []).append(m)
    return list(by.values())


def around(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def find_figures(raw) -> None:
    """Sets pg["i"] (figures as [x0, y0, x1, y1]) and pg["x"] (lines of text that are part of a figure) on every page."""
    hist, seen = Counter(), Counter()
    for pg in raw:
        for L in pg["l"]:
            hist[round(L[3] * 2) / 2] += len(L[0])
    body = hist.most_common(1)[0][0] if hist else 10
    spot = lambda m: tuple(round(v / 3) for v in m[:4]) + (m[4],)
    for pg in raw:
        seen.update({spot(m) for m in pg["m"]})
    for n, pg in enumerate(raw):
        W, H, L = pg["w"], pg["h"], pg["l"]
        boxes = [(x[1], x[2] - x[3] * 0.8, x[1] + x[4], x[2] + x[3] * 0.25) for x in L]
        letters = sum(len(x[0]) for x in L)
        marks = [m for m in pg.pop("m") if seen[spot(m)] < 3]
        side, figs = pg.pop("r"), []
        pg["i"], pg["x"] = [], []
        big = lambda m: m[2] - m[0] >= W * 0.85 and m[3] - m[1] >= H * 0.85
        if letters < 200 and any(m[4] == IMAGE and big(m) for m in marks):  # a picture that fills the page (page 1 is the cover)
            if pg["n"] > 0:
                pg["i"] = [[0, 0, W, H]]
            continue
        marks = [m for m in marks if not big(m) and not (m[2] - m[0] < 3 and m[3] - m[1] > H * 0.6)
                 and not (m[3] - m[1] < 3 and m[2] - m[0] > W * 0.6)]

        def within(b, l):
            return b[0] < (l[0] + l[2]) / 2 < b[2] and b[1] < (l[1] + l[3]) / 2 < b[3]

        def over(b, l):
            return l[2] > b[0] and l[0] < b[2]

        def near(b, rx):
            return any(rx.match(x[0]) and over(b, l) and (b[3] - 4 <= l[1] < b[3] + 40 or b[1] - 40 < l[3] <= b[1] + 4) for x, l in zip(L, boxes))

        def judge(group, depth):
            b = around(group)
            w, h = b[2] - b[0], b[3] - b[1]
            area = w * h
            if w < 40 or h < 30 or area < 2500 or h < H * 0.1 and (b[3] < H * 0.12 or b[1] > H * 0.9):
                return
            inside = [x for x, l in zip(L, boxes) if within(b, l)]
            dense = sum(len(x[0]) for x in inside) / area * 1000
            prose = sum(1 for x in inside if len(x[0]) >= 35 and x[3] >= body * 0.85)
            img, cur, straight = (sum(m[5] for m in group if m[4] == k) for k in (IMAGE, CURVED, STRAIGHT))
            shown = sum((m[2] - m[0]) * (m[3] - m[1]) for m in group if m[4] == IMAGE) / area
            ok = prose < 3
            if img and (shown > 0.4 or not cur and not straight):
                ok = ok and not (dense > 6 and shown < 0.4)
            elif ok:
                fig, tab = near(b, CAPTION), near(b, TABLECAP)
                ok = w >= 60 and h >= 45 and (fig or cur >= 3 or straight >= 8) and dense <= (
                    0 if tab and not fig else (12 if fig else 6) if cur >= 3 else 8 if fig else 2)
            if ok:
                figs.append([b, cur + straight >= 3 and shown < 0.6])
                return
            if cur >= 3 and not prose:
                odd.append(b)
            if depth > 2:
                return
            # a frame around text and a figure: look at what is inside the frame
            rest = [m for m in group if (m[2] - m[0]) * (m[3] - m[1]) < area * 0.6
                    and not (prose >= 3 and m[4] == STRAIGHT and (m[2] - m[0] > w * 0.9 or m[3] - m[1] > h * 0.9))]
            if rest and len(rest) < len(group):
                for c in clusters(rest):
                    judge(c, depth + 1)
            elif img and img < len(group):
                for c in clusters([m for m in group if m[4] == IMAGE]):
                    judge(c, 3)

        # the parts of one drawing can stand a little apart
        art = lambda c: any(m[4] == CURVED for m in c)
        prosy = lambda b: any(len(x[0]) >= 35 and x[3] >= body * 0.85 and within(b, l) for x, l in zip(L, boxes))
        close = lambda a, b, d: a[0] - b[2] < d and b[0] - a[2] < d and a[1] - b[3] < d and b[1] - a[3] < d and not prosy(around([a, b]))
        odd = []
        parts = [[c, around(c), art(c)] for c in clusters(marks)]
        while len(parts) <= 300 and (pair := next(((i, j) for i in range(len(parts)) for j in range(i + 1, len(parts))
                                                   if (parts[i][2] or parts[j][2]) and close(parts[i][1], parts[j][1], 14)), None)):
            c, _, _ = parts.pop(pair[1])
            c = parts[pair[0]][0] + c
            parts[pair[0]] = [c, around(c), True]
        for c, _, _ in parts:
            judge(c, 0)
        while pair := next(((f, o) for o in odd for f in figs if f[1] and close(f[0], o, 30)), None):  # small parts next to a drawing
            pair[0][0] = around([pair[0][0], pair[1]])
            odd.remove(pair[1])
        # names on the axes and parts of a drawing are often plain text next to it
        for b, drawn in figs:
            if not drawn:
                continue
            caps = [i for i, x in enumerate(L) if (CAPTION.match(x[0]) or TABLECAP.match(x[0])) and over(b, boxes[i])]
            middle = (b[1] + b[3]) / 2
            below = min([H] + [boxes[i][1] for i in caps if boxes[i][1] > middle])
            above = max([0] + [boxes[i][3] for i in caps if boxes[i][3] < middle])
            mid, foot, wide = (b[0] + b[2]) / 2, b[3], b[2] - b[0]
            left = (Counter(x[1] for x in L if len(x[0]) >= 35).most_common(1) or [(0, 0)])[0][0]

            def label(i):
                x, l = L[i], boxes[i]
                t = x[0]
                if i in caps or len(t) > 60:
                    return False
                return bool(x[3] <= body * 0.93 or len(t) <= 6 and not re.search(r"[.!?]$", t) or re.fullmatch(r"[\d\s.,:%$€£°+−–-]+", t)
                            or l[1] > foot - 2 and l[3] < below + 2 and below - foot < 60  # between the drawing and its caption
                            or abs((l[0] + l[2]) / 2 - mid) < wide * 0.06 and l[0] > left + 12 and not re.search(r"[.!?:,;]$", t))  # a title in the middle

            labels = [l for l in [boxes[i] for i in range(len(L)) if label(i)] + side if l[1] < below and l[3] > above]
            for _ in range(6):
                again = False
                for l in labels:
                    if l[0] >= b[0] - 0.5 and l[1] >= b[1] - 0.5 and l[2] <= b[2] + 0.5 and l[3] <= b[3] + 0.5:
                        continue
                    if l[0] < b[2] + 10 and l[2] > b[0] - 10 and l[1] < b[3] + 10 and l[3] > b[1] - 10:
                        b[:] = around([b, l])
                        again = True
                if not again:
                    break
        # figures that ended up on top of each other become one
        found = [b for b, _ in figs]
        hit = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
        while pair := next(((i, j) for i in range(len(found)) for j in range(i + 1, len(found)) if hit(found[i], found[j])), None):
            found[pair[0]] = around([found[pair[0]], found.pop(pair[1])])
        pg["i"] = sorted(([round(v, 1) for v in (max(0, b[0] - 2), max(0, b[1] - 2), min(W, b[2] + 2), min(H, b[3] + 2))] for b in found),
                         key=lambda b: (b[1], b[0]))
        pg["x"] = [i for i, x in enumerate(L) if x[3] < body * 1.4 and any(within(b, boxes[i]) for b in pg["i"])]


# ----------------------------------------------------------------------------- pictures
PIC_EDGE = 1400  # larger pictures are made smaller, to keep the audiobook file small
PIC_BOX = b"KokoroReaderPics"  # name of the part of the .m4b that holds the pictures


def pic_size(u: bytes):
    """Width, height and type from the first bytes of a picture file."""
    if u[1:4] == b"PNG":
        return int.from_bytes(u[16:20]), int.from_bytes(u[20:24]), "image/png"
    if u[:4] == b"GIF8":
        return int.from_bytes(u[6:8], "little"), int.from_bytes(u[8:10], "little"), "image/gif"
    if u[:4] == b"RIFF" and u[8:12] == b"WEBP":
        if u[12:16] == b"VP8X":
            return int.from_bytes(u[24:27], "little") + 1, int.from_bytes(u[27:30], "little") + 1, "image/webp"
        if u[12:16] == b"VP8L":
            v = int.from_bytes(u[21:25], "little")
            return (v & 0x3FFF) + 1, (v >> 14 & 0x3FFF) + 1, "image/webp"
        return int.from_bytes(u[26:28], "little") & 0x3FFF, int.from_bytes(u[28:30], "little") & 0x3FFF, "image/webp"
    if u[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(u):
            m = u[i + 1]
            if u[i] != 0xFF or m == 0xFF:
                i += 1
            elif 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
                return int.from_bytes(u[i + 7:i + 9]), int.from_bytes(u[i + 5:i + 7]), "image/jpeg"
            elif m == 0x01 or 0xD0 <= m <= 0xD9:
                i += 2
            else:
                i += 2 + int.from_bytes(u[i + 2:i + 4])
        return None
    tag = re.search(r"<svg\b[^>]*>", u[:4000].decode("utf-8", "replace"), re.I)
    if tag:
        def num(n):
            m = re.search(rf"\s{n}\s*=\s*[\"']\s*([\d.]+)\s*(?:px|pt)?\s*[\"']", tag[0], re.I)
            return float(m[1]) if m else 0

        v = re.search(r"viewBox\s*=\s*[\"']\s*[-\d.e]+[\s,]+[-\d.e]+[\s,]+([\d.]+)[\s,]+([\d.]+)", tag[0], re.I)
        w, h = (float(v[1]), float(v[2])) if v else (num("width"), num("height"))
        if w and h:
            W = num("width") or w
            return round(W), round(W * h / w), "image/svg+xml"
    return None


class Pictures:
    """The pictures of a book: [bytes, width, height, width on screen, type, description]"""

    def __init__(self):
        self.all = []

    def add(self, data, w, h, show, kind, alt=""):
        self.all.append([data, w, h, show, kind, alt])
        return len(self.all) - 1

    def file(self, u: bytes, alt: str) -> int:
        """A picture file from an EPUB; -1 for icons, lines and anything that is not a picture."""
        size = pic_size(u)
        if not size or size[0] < 40 or size[1] < 40:
            return -1
        w, h, kind = size
        show = w
        if kind not in ("image/svg+xml", "image/gif") and (max(w, h) > PIC_EDGE or len(u) > 150_000):
            import pymupdf

            try:
                with pymupdf.open(stream=u) as doc:
                    r = doc[0].rect
                    k = min(1, PIC_EDGE / max(w, h)) * w / r.width
                    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(k, k), alpha=False)
                    small = pix.tobytes("jpeg", jpg_quality=82)
                if len(small) < len(u):
                    u, w, h, kind = small, pix.width, pix.height, "image/jpeg"
            except Exception:
                pass  # keep it as it is
        return self.add(u, w, h, show, kind, alt)

    def figure(self, page, box) -> int:
        """A part of a PDF page"""
        import pymupdf

        r = pymupdf.Rect(box)
        k = min(3, 1400 / r.width, 1800 / r.height)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(k, k), clip=r, alpha=False, annots=False)
        if pix.is_unicolor:
            return -1  # nothing to see
        return self.add(pix.tobytes("jpeg", jpg_quality=85), pix.width, pix.height, round(r.width * 1.6), "image/jpeg")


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
    drop = [set(pg["x"]) for pg in raw]  # text that is part of a figure
    for n, pg in enumerate(raw):
        for z in ("top", "bot"):
            for i in cand[n][z]:
                if i in drop[n]:
                    continue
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

    blocks, cur, held, early = [], None, None, []
    for n, pg in enumerate(raw):
        placed = []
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
                placed.append((x, cur, True))
                prev = x
                continue
            new = not cur or cur["k"] != "p"
            if not new:
                if prev is None:
                    new = ends_sentence(cur["x"]) and bool(re.match(r"[A-Z\"“‘'(\d]", t))
                else:
                    dy = x[2] - prev[2]
                    # a figure in the middle of a sentence
                    split = bool(re.match(r"[a-z]", t)) and not ends_sentence(cur["x"]) and any(f[1] > prev[2] - body and f[3] < x[2] + 2 for f in pg["i"])
                    if dy > lh * 1.5:
                        new = not split
                    elif dy < -lh:
                        new = ends_sentence(cur["x"])
                    elif left + body * 0.8 < x[1] < left + body * 5 and ends_sentence(cur["x"]):
                        new = True
                    elif prev[4] < full * 0.7 and ends_sentence(cur["x"]):
                        new = True
            # a figure's caption can stand between the two halves of a sentence; the sentence goes on after it
            if (CAPTION.match(t) or TABLECAP.match(t)) and cur and cur["k"] == "p" and not ends_sentence(cur["x"]) \
                    and (prev is None or abs(x[2] - prev[2]) > lh * 1.2):
                held, new = cur, True
            elif new and held:
                if re.match(r"[a-z]", t):
                    cur, new = held, False
                held = None
            if new:
                cur = {"k": "p", "p": pg["n"], "x": t}
                blocks.append(cur)
            placed.append((x, cur, new))
            if new:
                pass
            elif re.search(r"[a-z]-$", cur["x"]) and re.match(r"[a-z]", t) or re.search(r"[A-Z]-$", cur["x"]) and re.match(r"[A-Z]{2}", t):
                cur["x"] = join_hyphen(cur["x"], t)
            else:
                cur["x"] += " " + t
            prev = x
        # a figure goes before its caption, or else after the paragraph above it, or before the one below it
        for f in pg["i"]:
            mine = [e for e in placed if e[0][1] < f[2] and e[0][1] + e[0][4] > f[0]]
            pic = (f[4], pg["n"])
            name = next((b for x, b, first in mine if first and CAPTION.match(x[0]) and f[3] - 4 < x[2] < f[3] + 45), None)
            up = next((b for x, b, _ in reversed(mine) if x[2] <= f[1] + 4), None)
            down = next(((b, first) for x, b, first in mine if x[2] > f[3] - 4), None)
            if name:
                name.setdefault("pre", []).append(pic)
            elif up:
                up.setdefault("post", []).append(pic)
            elif down:
                down[0].setdefault("pre" if down[1] else "post", []).append(pic)
            elif cur:
                cur.setdefault("post", []).append(pic)
            else:
                early.append(pic)
    if early and blocks:
        blocks[0]["pre"] = early + blocks[0].get("pre", [])
    out = []
    for b in blocks:
        if re.search(r"[A-Za-z0-9]", b["x"]):
            out.append(b)
        elif out and (b.get("pre") or b.get("post")):
            out[-1]["post"] = out[-1].get("post", []) + b.get("pre", []) + b.get("post", [])
    return out, rep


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


# ----------------------------------------------------------------------------- EPUB -> blocks
# An EPUB is a zip of web pages with a reading order and a contents list, so headings, paragraphs and notes
# come from the book itself. index.html has the same rules in JavaScript; keep the two in step.
NOTE, LIST, PAGE_CHARS = 1, 2, 1800  # flags on a block, and letters per "page"
NA, NZ, BRK = "\ue000", "\ue001", "\ue002"  # inline marks: note reference start and end, line break
BLOCK_TAGS = set("address article aside blockquote body caption center dd details div dl dt fieldset figcaption figure footer form "
                 "h1 h2 h3 h4 h5 h6 header hgroup hr li main ol p pre section summary table tbody tfoot thead tr ul".split())
DROP_TAGS = set("audio button canvas head iframe input nav noscript object rp rt script select style template textarea title video".split())
VOID_TAGS = set("area base br col embed hr img input link meta param source track wbr".split())
NOTE_TYPE = re.compile(r"(?:^|[\s-])(?:foot|end|rear)notes?(?=\s|$)", re.I)
NOTE_CLASS = re.compile(r"(?:^|[\s_-])(?:id)?(?:foot|end|rear)notes?(?=[\s_-]|$)", re.I)
PAGE_CLASS = re.compile(r"(?:^|[\s_-])(?:page-?num(?:ber)?|page-?no|page-?break|folio)(?=[\s_-]|$)", re.I)
HEAD_LABEL = re.compile(rf"(?:(?:chapter|part|book|section|act)\s+{NUM}|{NUM})[.:]?", re.I)
PARTLIKE = re.compile(rf"(?:part|book|volume|section)\s+{NUM}(?![\w])", re.I)
IS_LIST = re.compile(r"(?:(?:table of )?contents|(?:general |subject |name )?index)", re.I)
IS_NOTES = re.compile(r"(?:(?:end|foot)?notes(?: and (?:references|sources))?|references|(?:selected )?bibliography|works cited)", re.I)
NOT_SAID = re.compile(r"(?:(?:front |back |book )?cover(?: page| image)?|(?:half )?title(?: page)?|half-?title(?: page)?|"
                      r"copyright(?: page| notice)?|start|begin reading|(?:table of )?contents|landmarks)", re.I)


class Node:
    __slots__ = ("tag", "attrs", "kids")

    def __init__(self, tag, attrs=()):
        self.tag, self.attrs, self.kids = tag.split(":")[-1], {k: v or "" for k, v in attrs}, []

    def text(self) -> str:
        return "".join(k if isinstance(k, str) else k.text() for k in self.kids)

    def all(self, name):
        for k in self.kids:
            if not isinstance(k, str):
                if k.tag == name:
                    yield k
                yield from k.all(name)

    def nodes(self):
        return [k for k in self.kids if not isinstance(k, str)]

    def attr(self, *names) -> str:
        return next((self.attrs[n] for n in names if self.attrs.get(n)), "")


class Markup(HTMLParser):
    """A forgiving reader for XHTML, OPF and NCX files."""

    def __init__(self, text: str, xml: bool = False):
        super().__init__(convert_charrefs=True)
        self.root, self.xml = Node("#root"), xml
        self.stack = [self.root]
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs)
        self.stack[-1].kids.append(n)
        if self.xml or n.tag not in VOID_TAGS:
            self.stack.append(n)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].kids.append(Node(tag, attrs))

    def handle_endtag(self, tag):
        tag = tag.split(":")[-1]
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        self.stack[-1].kids.append(data)

    def unknown_decl(self, data):
        if data.startswith("CDATA["):
            self.stack[-1].kids.append(data[6:])


def decode_text(u: bytes) -> str:
    enc = "utf-8-sig"
    if u[:2] in (b"\xff\xfe", b"\xfe\xff"):
        enc = "utf-16"
    elif (m := re.search(rb"(?:encoding|charset)\s*=\s*[\"']?\s*([\w-]+)", u[:600], re.I)) and not m[1].lower().startswith((b"utf-8", b"utf8", b"utf-16", b"utf16")):
        enc = m[1].decode()
        if enc.lower() in ("iso-8859-1", "latin1", "us-ascii", "ascii"):  # browsers read these as Windows text
            enc = "cp1252"
    try:
        return u.decode(enc, "replace")
    except LookupError:
        return u.decode("utf-8", "replace")


def path_of(base: str, href: str) -> tuple[str, str]:
    """ "../Text/ch%201.xhtml#a" seen from "OEBPS/nav.xhtml" -> ("Text/ch 1.xhtml", "a") """
    p, _, frag = href.partition("#")
    if re.match(r"[a-z][a-z0-9+.-]*:", p, re.I):
        return "", ""
    parts = base.split("/")[:-1] if p else base.split("/")
    for x in unquote(p.split("?")[0]).split("/") if p else []:
        if x == "..":
            del parts[-1:]
        elif x and x != ".":
            parts.append(x)
    return "/".join(parts), unquote(frag.split("#")[0])


def plain(s: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in s.lower()).split())


def has_text(s: str) -> bool:
    return any(c.isalnum() for c in s)


def no_notes(s: str) -> str:
    s = re.sub(rf"\s*{NA}[^{NZ}]*{NZ}(?=\s*[,.;:!?)]|[\"”’'\]])", "", s)
    return re.sub(rf"{NA}[^{NZ}]*{NZ}", " ", s)


def unmark(s: str) -> str:
    return s.replace(NA, " ").replace(NZ, "")


def epub_page(body: Node, path: str, out: list, anchors: dict, refs: list, pics: list) -> None:
    """One page of the book -> blocks {k: h or p, x: text, f: flags, lv: heading level, lk: share of the text that is links}"""
    st = {"buf": "", "linked": 0, "alt": "", "held": []}

    def pic(x, in_heading):
        src = path_of(path, x.attr("src", "xlink:href", "href"))[0]
        if src:
            (st["held"] if in_heading else pics).append(
                {"src": src, "doc": path, "alt": fix(x.attr("alt")), "at": len(out) + (1 if has_text(unmark(st["buf"])) else 0)})

    def flush(c):
        put(c)
        if c.get("h"):  # pictures in a heading come after it
            for p in st["held"]:
                p["at"] = len(out)
                pics.append(p)
            st["held"] = []

    def put(c):
        raw, links, h, a = st["buf"], st["linked"], c.get("h", 0), st["alt"]
        st["buf"], st["linked"] = "", 0
        if h:
            st["alt"] = ""
        lines = [x for x in map(fix, raw.split(BRK)) if has_text(unmark(x))]
        if len(lines) > 1 and h and HEAD_LABEL.fullmatch(lines[0]):
            x = re.sub(r"[.:]$", "", lines[0]) + ": " + " ".join(lines[1:])
        else:
            x = " ".join(lines)
        if not x and h and has_text(a):
            x = fix(a)  # a chapter title drawn as a picture
        if not x:
            return
        if not has_text(no_notes(x)):
            x = fix(unmark(x))  # a line that is only a number, such as a chapter number that links back
        is_h = bool(h) and len(x) < 200
        out.append({"k": "h" if is_h else "p", "x": x, "f": NOTE if c.get("note") else 0, "lv": h if is_h else 9,
                    "lk": links / max(1, len(unmark(x)))})

    def walk(n, c):
        for x in n.kids:
            if isinstance(x, str):
                st["buf"] += x
                if c.get("link"):
                    st["linked"] += len(x.strip())
                continue
            tag = x.tag
            block = tag in BLOCK_TAGS
            ident = x.attr("id", "xml:id") or (x.attr("name") if tag == "a" else "")
            if block and not c.get("h"):
                flush(c)
            elif block:
                st["buf"] += BRK
            if ident:
                anchors[f"{path}#{ident}"] = len(out)
            if tag in DROP_TAGS or "hidden" in x.attrs or re.search(r"display\s*:\s*none", x.attr("style"), re.I):
                continue
            cls, typ = x.attr("class"), x.attr("epub:type") + " " + x.attr("role")
            if re.search("pagebreak", typ, re.I) or PAGE_CLASS.search(cls) and len(x.text().strip()) <= 12:
                continue  # printed page numbers
            if tag == "br":
                st["buf"] += BRK
                continue
            if tag in ("img", "image"):
                pic(x, c.get("h"))
                if c.get("h"):
                    st["alt"] += " " + x.attr("alt")
                continue
            if tag == "math":
                st["buf"] += x.attr("alttext") or x.text()
                continue
            if tag == "svg":
                for t in x.all("image"):
                    pic(t, c.get("h"))
                if c.get("h"):
                    st["alt"] += " " + " ".join(t.text() for t in x.all("title"))
                for t in x.all("text"):
                    st["buf"] += " " + t.text()
                continue
            d, t = dict(c), x.text().strip()
            if re.fullmatch(r"h[1-6]", tag):
                d["h"] = int(tag[1])
            note_box = bool(NOTE_TYPE.search(re.sub("noteref", "", typ, flags=re.I)) or block and NOTE_CLASS.search(cls))
            if note_box and block:
                d["note"] = True
            ref = note_box and not block
            if tag == "a":
                href = x.attr("href", "xlink:href")
                if href and not re.match(r"[a-z][a-z0-9+.-]*:", href, re.I):
                    d["link"] = True
                # "word.12" with a link on 12 is a note; "see chapter 12" (after a space) is not
                mark = re.fullmatch(r"[\[(]?(?:[0-9]{1,4}|[*†‡§¶]{1,3})[\])]?", t)
                loose = re.fullmatch(r"[\[(]?(?:[0-9]{1,4}|[*†‡§¶]{1,3}|[ivxlc]{1,6}|[a-z])[\])]?", t, re.I)
                buf = st["buf"]
                ref = bool(ref or re.search("noteref", typ, re.I) or c.get("sup") and loose or t and "#" in x.attr("href") and not c.get("h") and (
                    mark and buf != "" and not re.search(rf"[\s{BRK}]$", buf) or re.fullmatch(r"\[[0-9]{1,4}\]", t)))
                if not ref and len(x.nodes()) == 1 and x.nodes()[0].tag == "sup" and loose and href:
                    ref = True
                if ref and href and not c.get("note"):
                    refs.append("#".join(path_of(path, href)))
            elif tag == "sup" and re.fullmatch(r"[\s0-9,*†‡§\[\]–-]+", t) and next(x.all("a"), None) is None:
                before = st["buf"].replace(NA, "").replace(NZ, "")[-1:]
                if before and (before.isalpha() or before in ".,;:!?\"”’')]…"):
                    ref = True  # a raised note number after a word
                elif re.match(r"[0-9]", before) and not c.get("ref"):
                    st["buf"] += "^"  # a power, as in 10^6
            if tag == "sup":
                d["sup"] = True
            if tag in ("td", "th"):
                e = st["buf"].rstrip()[-1:]
                if e and e not in ",.;:!?" + BRK:
                    st["buf"] = st["buf"].rstrip() + ", "
                elif e:
                    st["buf"] += " "
            if ref and not c.get("ref"):
                d["ref"] = True
                st["buf"] += NA
                walk(x, d)
                st["buf"] += NZ
            else:
                walk(x, d)
            if block and not c.get("h"):
                flush(d)
            elif block:
                st["buf"] += BRK
            if tag == "sup" and not ref and re.fullmatch(r"[0-9]+", t) and fix(st["buf"]) == t:
                st["buf"] += " "  # "1 See Smith" inside a note

    walk(body, {})
    flush({})


def epub_toc(root: Node, base: str, nav: bool) -> list:
    """The contents list as [{t: title, at: (path, id), d: depth}]"""
    out = []
    if nav:
        navs = list(root.all("nav"))
        n = next((x for x in navs if re.search(r"(?:^|\s)toc(?:\s|$)", x.attr("epub:type"))), navs[0] if navs else None)

        def items(ol, d):
            for li in ol.nodes():
                if li.tag != "li":
                    continue
                kids = li.nodes()
                sub = next((k for k in kids if k.tag == "ol"), None)
                a = next((k for k in kids if k is not sub and (k.tag == "a" or next(k.all("a"), None))), None)
                link = a and (a if a.tag == "a" else next(a.all("a")))
                label = link or next((k for k in kids if k is not sub), None)
                if label:
                    out.append({"t": fix(label.text()), "at": path_of(base, link.attr("href")) if link and link.attr("href") else None, "d": d})
                if sub:
                    items(sub, d + 1)

        ol = n and next(n.all("ol"), None)
        if ol:
            items(ol, 0)
    else:
        def point(p, d):
            for x in p.nodes():
                if x.tag != "navpoint":
                    continue
                label = next((k for k in x.nodes() if k.tag == "navlabel"), None)
                src = next((k for k in x.nodes() if k.tag == "content"), None)
                if label:
                    out.append({"t": fix(label.text()), "at": path_of(base, src.attr("src")) if src else None, "d": d})
                point(x, d + 1)

        m = next(root.all("navmap"), None)
        if m:
            point(m, 0)
    return [x for x in out if has_text(x["t"])]


def epub_majors(toc: list, total: int, title: str) -> None:
    """Which contents entries are chapters? Top-level ones, and the ones inside a part (or inside an entry for the whole book)."""
    def kids(i):
        r, j = [], i + 1
        while j < len(toc) and toc[j]["d"] > toc[i]["d"]:
            if toc[j]["d"] == toc[i]["d"] + 1:
                r.append(j)
            j += 1
        return r

    def following(i):
        return next((toc[j]["c"] for j in range(i + 1, len(toc)) if toc[j]["d"] <= toc[i]["d"]), total)

    def visit(items, alone):
        for i in items:
            toc[i]["m"] = True
            k = kids(i)
            if k and (PARTLIKE.match(toc[i]["t"]) or plain(toc[i]["t"]) == plain(title) or alone and len(k) > 1
                      or len(k) > 2 and following(i) - toc[i]["c"] > total * 0.4):
                visit(k, False)

    top = [i for i, x in enumerate(toc) if x["d"] == 0]
    visit(top, len(top) == 1)


def epub_finish(blocks: list, docs: dict, anchors: dict, refs: list, toc: list, title: str, pics: list):
    # 1. where every contents entry points: a block number, and how much text comes before it
    total = [0]
    for b in blocks:
        total.append(total[-1] + len(b["x"]))
    keep, met = [], set()
    for t in toc:
        if t["at"]:
            d = docs.get(t["at"][0])
            if not d:
                continue
            if d[0] == d[1]:  # only a picture: kept when it is a part title, and read before the next page
                if PARTLIKE.match(t["t"]):
                    keep.append(t)
                continue
            i = anchors.get("#".join(t["at"])) if t["at"][1] else d[0]
            if i is None:  # the link leads nowhere: look for the title itself on that page
                T = plain(t["t"])
                i = next((j for j in range(*d) if len(blocks[j]["x"]) < 200 and plain(no_notes(blocks[j]["x"])) == T), None)
                if i is None:
                    if t["at"][0] in met:
                        continue
                    i = d[0]
            met.add(t["at"][0])
            t["i"], t["end"], t["page"] = min(i, d[1] - 1), d[1], True
        keep.append(t)
    toc = keep
    for k in range(len(toc) - 1, -1, -1):  # a part title without a page of its own
        if "i" not in toc[k]:
            n = toc[k + 1] if k + 1 < len(toc) else {"i": len(blocks), "end": len(blocks)}
            toc[k]["i"], toc[k]["end"] = n["i"], n["end"]
    for t in toc:
        t["c"] = total[t["i"]]
    epub_majors(toc, total[-1], title)

    # 2. make sure every entry has a heading in the text
    add, taken = defaultdict(list), {}
    for e, t in enumerate(toc):
        T = plain(t["t"])

        def fits(b):
            n = plain(no_notes(b["x"]))
            return bool(n) and len(b["x"]) < 140 and (n == T or T.startswith(n + " ") or T.endswith(" " + n)
                                                       or n.startswith(T + " ") and len(b["x"]) < len(T) + 40)

        hit, skipped = -1, 0
        again = taken.get(t["i"]) == "page"
        exact = again or not t.get("page")  # only a matching heading will do when another entry starts here, or when this one has no link
        for j in range(t["i"], min(t["i"] + 5, t["end"])):
            b = blocks[j]
            if hit >= 0 and b["k"] == "h" and "e" in b:
                break
            if b["k"] == "h" and not fits(b) and "e" not in b and not exact:
                if hit >= 0:
                    break
                hit = j
            elif fits(b) and b.get("e", e) == e:
                if b["k"] != "h":
                    b["k"], b["lv"] = "h", min(6, t["d"] + 1)
                if hit < 0:
                    hit = j
            else:
                skipped += 1
                if hit >= 0 or len(b["x"]) > 140 or skipped > 2:
                    break
        if hit >= 0:
            b = blocks[hit]
            b["e"], b["t"] = e, t["t"]
            if t.get("m"):
                b["m"] = True
        elif again:
            continue
        elif not NOT_SAID.fullmatch(t["t"]) and t["i"] < len(blocks):
            add[t["i"]].append({"k": "h", "x": t["t"], "f": 0, "lv": min(6, t["d"] + 1), "lk": 0, "e": e, "m": t.get("m", False), "t": t["t"]})
        elif t.get("m") and t["i"] < len(blocks) and not blocks[t["i"]].get("m"):
            blocks[t["i"]]["m"], blocks[t["i"]]["t"] = True, t["t"]
        if t["i"] not in taken or t.get("page"):
            taken[t["i"]] = "page" if t.get("page") else "part"

    # 3. notes that a note number in the text points to
    for r in refs:
        i = anchors.get(r)
        if i is not None and i < len(blocks) and blocks[i]["k"] == "p" and re.match(r"[\[(]?(?:[0-9]|[*†‡§¶])", unmark(blocks[i]["x"]).strip()):
            blocks[i]["f"] |= NOTE

    # pictures belong to the paragraph after them in the same file, or else to the one before
    for p in pics:
        a, z = docs[p["doc"]]
        if (p["at"] < z or a == z) and p["at"] < len(blocks):
            blocks[p["at"]].setdefault("pre", []).append(p)
        elif z > 0:
            blocks[z - 1].setdefault("post", []).append(p)

    # 4. put it together: new headings go in, "Chapter 1" + "The Beginning" become one heading
    starts, out = {d[0] for d in docs.values()}, []
    for i, b in enumerate(blocks):
        for k, x in enumerate([*add.get(i, []), b]):
            p = out[-1] if out else None
            if i in starts and k == 0:
                x["doc"] = True
            if p and p["k"] == "h" and x["k"] == "h" and not x.get("doc") and HEAD_LABEL.fullmatch(p["x"]) \
                    and not HEAD_LABEL.fullmatch(x["x"]) and not ("e" in x and "e" in p):
                p["x"] = re.sub(r"[.:]$", "", p["x"]) + ": " + x["x"]
                if x.get("m"):
                    p["m"] = True
                if "e" in x:
                    p["e"], p["t"] = x["e"], x["t"]
                if x.get("pre") or x.get("post"):
                    p["post"] = p.get("post", []) + x.get("pre", []) + x.get("post", [])
            else:
                out.append(x)

    # 5. contents pages, indexes and note sections are marked, so they can be skipped
    for i, b in enumerate(out):
        names = [re.sub(r"[.:]$", "", fix(unmark(s))) for s in (b["x"], b.get("t", ""))]
        flag = 0
        if b["k"] == "h" or b.get("m"):
            flag = LIST if any(IS_LIST.fullmatch(s) for s in names) else NOTE if any(IS_NOTES.fullmatch(s) for s in names) else 0
        if flag:
            for j in range(i, len(out)):
                x = out[j]
                if j > i and (x.get("m") or not b.get("m") and (x["k"] == "h" and x["lv"] <= b["lv"] or x.get("doc"))):
                    break
                x["f"] |= flag
    i = 0
    while i < len(out):  # a long run of lines that are only links is a contents list too
        j, n, last = i, 0, i
        while j < len(out) and (j == i or not out[j].get("doc")) and j - last < 2:
            if out[j]["lk"] >= 0.7:
                n, last = n + 1, j + 1
            j += 1
        if n >= 5:
            for k in range(i, last):
                out[k]["f"] |= LIST
            i = last
        else:
            i += 1

    # the name in the contents list can say more than the heading: "190" -> "190 A Four-Leaved Clover"
    for b in out:
        a, h = plain(b.get("t", "")), plain(no_notes(b["x"]))
        b["name"] = b["t"] if a and a != h and (b["k"] != "h" or f" {h} " in f" {a} ") else ""

    # 6. pages: an EPUB has none, so count about one printed page of text, starting fresh with every file
    p, room = -1, 0
    for b in out:
        if p < 0 or b.get("doc") and room < PAGE_CHARS or room <= 0:
            p, room = p + 1, PAGE_CHARS
        b["p"] = p
        room -= len(unmark(b["x"]))
    return out, p + 1


def cover_jpeg(data: bytes) -> bytes | None:
    import pymupdf

    try:
        pix = pymupdf.Pixmap(data)
        if pix.colorspace is None or pix.colorspace.n != 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        if pix.alpha:
            pix = pymupdf.Pixmap(pix, 0)
        while max(pix.width, pix.height) > 3200:
            pix.shrink(1)
        return pix.tobytes("jpeg")
    except Exception:
        return None


def read_epub(book: Path, pictures):
    """Returns (blocks, pages, title and author, cover). Also reads the unpacked .epub folders that Apple Books makes."""
    if book.is_dir():
        files = {str(p.relative_to(book)): p for p in book.rglob("*") if p.is_file()}
        read = lambda n: files[n].read_bytes()
        names = list(files)
    else:
        try:
            z = zipfile.ZipFile(book)
        except zipfile.BadZipFile:
            sys.exit("This EPUB is damaged or not complete.")
        names, read = z.namelist(), z.read
    lower = {n.lower(): n for n in names}
    real = lambda p: p if p in names else lower.get(p.lower())

    def text(p):
        n = real(p)
        return decode_text(read(n)) if n else ""

    drm = "This EPUB is copy protected (DRM), so its text cannot be read. Use a copy without protection."
    try:
        box = next(Markup(text("META-INF/container.xml"), True).root.all("rootfile"), None)
        opf = box.attr("full-path") if box else ""
        if not real(opf):
            opf = next((n for n in names if n.lower().endswith(".opf")), None)
        if not opf:
            sys.exit("This file is not an EPUB book.")
        pack = Markup(text(opf), True).root
        items = {x.attr("id"): {"path": path_of(opf, x.attr("href"))[0], "type": x.attr("media-type").lower(),
                                "props": f' {x.attr("properties")} '} for x in pack.all("item")}
        is_page = lambda i: bool(i) and bool(re.search("html|oeb1-document", i["type"]) or re.search(r"\.x?html?$", i["path"], re.I))
        refs_in = list(pack.all("itemref"))
        order = lambda l: [i for i in (items.get(x.attr("idref")) for x in l) if is_page(i)]
        spine = order([x for x in refs_in if x.attr("linear").lower() != "no"]) or order(refs_in)
        # copy protection: the book's own pages are encrypted (encrypted fonts are harmless)
        lock = text("META-INF/encryption.xml")
        if lock:
            enc = {path_of("x", x.attr("uri"))[0] for x in Markup(lock, True).root.all("cipherreference")}
            if any(i["path"] in enc for i in spine):
                sys.exit(drm)
        field = lambda name: [t for t in (fix(x.text()) for x in pack.all(name)) if t]
        title, author = (field("title") or [""])[0], ", ".join(field("creator")[:3])

        blocks, docs, anchors, refs, pics = [], {}, {}, [], []
        for it in spine:
            if it["path"] in docs:
                continue
            start, t = len(blocks), text(it["path"])
            if t:
                root = Markup(t).root
                epub_page(next(root.all("body"), root), it["path"], blocks, anchors, refs, pics)
            docs[it["path"]] = (start, len(blocks))
        # contents list: the EPUB 3 navigation page, or the older NCX file
        toc = []
        nav = next((i for i in items.values() if " nav " in i["props"]), None)
        if nav and real(nav["path"]):
            toc = epub_toc(Markup(text(nav["path"])).root, nav["path"], True)
        if not toc:
            sp = next(pack.all("spine"), None)
            ncx = items.get(sp.attr("toc") if sp else "") or next(
                (i for i in items.values() if "ncx" in i["type"] or i["path"].lower().endswith(".ncx")), None)
            if ncx and real(ncx["path"]):
                toc = epub_toc(Markup(text(ncx["path"]), True).root, ncx["path"], False)
        blocks, pages = epub_finish(blocks, docs, anchors, refs, toc, title, pics)

        # cover picture: named in the book, or the first picture of the first page
        pic = next((i for i in items.values() if " cover-image " in i["props"]), None)
        if not pic:
            v = next((x.attr("content") for x in pack.all("meta") if x.attr("name") == "cover"), "")
            pic = items.get(v) or next((i for i in items.values() if v and i["path"] == path_of(opf, v)[0]), None)
        page = spine[0]["path"] if spine else None
        if pic and not pic["type"].startswith("image/"):
            page, pic = (pic["path"] if is_page(pic) else page), None
        if not pic and page:
            root = Markup(text(page)).root
            im = next(root.all("img"), None) or next(root.all("image"), None)
            href = im.attr("src", "xlink:href", "href") if im else ""
            pic = {"path": path_of(page, href)[0]} if href else None
        art = real(pic["path"]) if pic else None
        cover = cover_jpeg(read(art)) if art else None

        # the pictures themselves, without the cover and without ornaments that come back again and again
        uses, got, first = Counter(p["src"] for p in pics), {}, {i["path"] for i in spine[:2]}
        for p in pics if pictures else []:
            src = p["src"]
            if uses[src] > 3 or pic and src == pic["path"] and p["doc"] in first or not real(src):
                continue
            if src not in got:
                got[src] = pictures.file(read(real(src)), p["alt"])
            if got[src] >= 0:
                p["n"] = got[src]
        for b in blocks:
            for s in ("pre", "post"):
                if s in b:
                    b[s] = [(p["n"], b["p"]) for p in b[s] if "n" in p]
    except RuntimeError as e:  # a zip with a password
        sys.exit(drm if "encrypted" in str(e) else f"Could not read this EPUB: {e}")
    if sum(len(b["x"]) for b in blocks) < 200:
        sys.exit("No text found. This EPUB seems to hold only pictures of pages.")
    return blocks, pages, {"title": title, "author": author}, cover


def clean_epub(blocks: list, o):
    """What is read aloud: without contents lists and indexes, and without notes unless they are wanted."""
    rep, out = Counter(), []
    for b in blocks:
        if b["f"] & LIST:
            rep["contents and index lines"] += 1
            continue
        if b["f"] & NOTE and o.footnotes:
            rep["notes"] += 1
            continue
        x = b["x"]
        if o.footnotes:
            rep["note numbers"] += x.count(NA)
            x = no_notes(x)
        else:
            x = unmark(x)
        if o.citations:
            x = re.sub(r"\s?\[\d+(?:\s*[,–-]\s*\d+)*\]", "", x)
        x = fix(x)
        if has_text(x):
            out.append({"k": b["k"], "p": b["p"], "x": x, "name": b["name"], "start": bool(b.get("m")), "pre": b.get("pre", []), "post": b.get("post", [])})
        elif out:
            out[-1]["post"] = out[-1]["post"] + b.get("pre", []) + b.get("post", [])
    return out, +rep


def epub_chapters(blocks: list, book_title: str) -> list:
    """Chapters as the book's own contents list has them. A part title joins the chapter after it."""
    out, cur = [], {"title": "", "blocks": []}
    for b in blocks:
        if b["start"] and cur["blocks"]:
            out.append(cur)
            cur = {"title": "", "blocks": []}
        if b["start"]:
            cur["title"] = b["name"] or b["x"]
        cur["blocks"].append(b)
    out.append(cur)
    chaps, lead = [], None
    for c in out:
        c["title"] = c["title"] or book_title
        if lead:  # "Part One" has no text of its own
            c = {"title": f'{lead["title"]}: {c["title"]}', "blocks": lead["blocks"] + c["blocks"]}
            lead = None
        if all(b["k"] == "h" for b in c["blocks"]) and c is not out[-1]:
            lead = c
        else:
            chaps.append(c)
    if lead:
        chaps.append(lead)
    for c in chaps:
        c["title"] = c["title"][:120]
        c["blocks"] = [{k: b[k] for k in ("k", "p", "x", "pre", "post")} for b in c["blocks"]]
    return chaps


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
    ap = argparse.ArgumentParser(description="Turn a PDF or EPUB book into an .m4b audiobook with the Kokoro voice.")
    ap.add_argument("pdf", nargs="?", type=Path, metavar="book", help="the PDF or EPUB file")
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
    ap.add_argument("--out", type=Path, help="output file (default: next to the book, .m4b)")
    ap.add_argument("--pages", help='PDF: only these pages, e.g. "7-312" to skip front matter and the index')
    ap.add_argument("--no-pictures", action="store_true", help="leave the book's pictures out (they are kept by default)")
    ap.add_argument("--chapters", help='only these chapters, e.g. "3-14". Use --text-only to see the numbered list')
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
        ap.error("give the PDF or EPUB file")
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
    pics = None if a.no_pictures else Pictures()
    log(f"Reading {a.pdf.name} ...")
    with (open(os.devnull, "rb") if a.pdf.is_dir() else open(a.pdf, "rb")) as f:
        epub = a.pdf.is_dir() or f.read(2) == b"PK"
    if epub:
        if a.pages:
            sys.exit("An EPUB has no fixed pages. Use --chapters instead; --text-only shows the numbered list.")
        blocks, n_pages, meta, cover = read_epub(a.pdf, pics)
        blocks, rep = clean_epub(blocks, o)
        if any(b["start"] for b in blocks):
            chaps = epub_chapters(blocks, meta["title"] or a.pdf.stem)
        else:  # no contents list: go by the headings, as for a PDF
            chaps = chapters_of([{k: b[k] for k in ("k", "p", "x", "pre", "post")} for b in blocks], None, o)
    else:
        raw, meta, cover = extract(a.pdf, a.pages, pics)
        n_pages = len(raw)
        blocks, rep = clean(raw, o)
        chaps = chapters_of(blocks, raw, o)
    for i, c in enumerate(chaps, 1):
        c["n"] = i
    if a.chapters:
        keep = parse_pages(a.chapters, len(chaps))
        if not keep:
            sys.exit(f"This book has {len(chaps)} chapters.")
        chaps = [c for i, c in enumerate(chaps) if i in keep]
    title = (meta.get("title") or "").strip()
    if len(title) < 3 or re.search(r"^(untitled|microsoft)|\.(docx?|pdf|indd)$", title, re.I):
        title = a.pdf.stem.replace("_", " ")
    author = (meta.get("author") or "").strip()
    if not author or author.lower() in ("anonymous", "unknown", "user", "admin"):
        author = "Unknown author"
    total_chars = sum(len(b["x"]) for c in chaps for b in c["blocks"])
    removed = ", ".join(f"{v} {k}" for k, v in rep.items()) or "nothing"
    log(f"  {'about ' if epub else ''}{n_pages} pages, {len(chaps)} chapters, {total_chars:,} characters "
        f"(about {fmt_dur(total_chars / 15 / a.speed)} of audio). Removed: {removed}.")
    placed = [n for c in chaps for b in c["blocks"] for n, _ in b.get("pre", []) + b.get("post", [])]
    if pics and placed:
        log(f"  {len(placed)} pictures, kept for read-along in Kokoro Reader. Use --no-pictures to leave them out.")

    stem = a.out.with_suffix("") if a.out else a.pdf.with_suffix("")
    if a.text_only:
        txt = stem.with_suffix(".txt")
        with open(txt, "w", encoding="utf-8") as f:
            for c in chaps:
                f.write(f"\n\n===== {c['n']}. {c['title']} =====\n\n")
                log(f"  {c['n']:3d}. {c['title']}")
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
        sig = hashlib.sha1(json.dumps([[{k: b[k] for k in ("k", "p", "x")} for b in chaps[ci]["blocks"]], engine_key]).encode()).hexdigest()[:12]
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
        pic_table, pic_data, pic_start = [], [], {}
        for c, tl, d in zip(chaps, timelines, durations):
            # each picture is noted as [paragraph, 0 before it or 1 after it, page, start, length, width, height, width on screen, type, description]
            spoken = [bool(groups(sentences(b["x"]))) for b in c["blocks"]]
            at = len(blocks_out) - 1
            for b, said in zip(c["blocks"], spoken):
                at += said
                here = min(max(at, 0), len(blocks_out) + len(tl) - 1)
                for side, name in ((0, "pre"), (1, "post")):
                    for n, page in b.get(name, []):
                        data, w, h, show, kind, alt = pics.all[n]
                        if n not in pic_start:
                            pic_start[n] = sum(map(len, pic_data))
                            pic_data.append(data)
                        pic_table.append([here, side, page + 1, pic_start[n], len(data), w, h, show, kind, alt])
            for k, p, ss in tl:
                blocks_out.append([k, p, [[s, t + off] for s, t in ss]])
            off += int(round(d * 1000))
        sync = {"kokoroReader": 1, "title": title, "author": author, "voice": a.voice if a.engine == "kokoro" else tts.label, "pages": n_pages,
                "duration": off, "blocks": blocks_out}
        if pic_table:
            sync["pics"] = pic_table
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
        if pic_data:  # the pictures go in a part of their own at the end, which other players skip
            size = 24 + sum(map(len, pic_data))
            with open(out, "ab") as f:
                f.write(size.to_bytes(4) + b"uuid" + PIC_BOX)
                f.writelines(pic_data)
        unused = set(files) - set(wanted) - {w.with_suffix(".json") for w in wanted}
        for p in unused:  # old takes from earlier settings
            p.unlink(missing_ok=True)
    total = sum(durations)
    el = time.time() - t0
    log(f"Done: {out}  ({fmt_dur(total)} of audio, {out.stat().st_size / 1e6:.0f} MB, made in {fmt_dur(el)})")
    if not a.preview:
        shutil.rmtree(work, ignore_errors=True)
    log("Send it to your iPhone with AirDrop; it opens in Apple Books." + (" The pictures show in Kokoro Reader." if pic_table else ""))


if __name__ == "__main__":
    main()
