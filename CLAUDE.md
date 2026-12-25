# Kokoro Reader: notes for Claude

Kokoro Reader is a personal iPhone web app that reads PDF and EPUB books aloud with the Kokoro-82M voice,
fully on the device. A companion Mac script turns them into `.m4b` audiobooks that the app can
play with read-along highlighting. This file is the hand-over for new sessions: read it first.

## Working with the owner

- Ask before assuming anything about the owner, his devices or his books. Confirm, then act.
- No em dashes anywhere: UI text, docs, commit messages, replies. Use commas, colons or parentheses.
- UI copy is short, plain and in sentence case. iPhone is the main target (390 px wide, safe areas).
- He pushes from his Mac terminal. Claude's Cowork shell can read the repo but cannot `git push`
  (blocked by policy), and git there leaves `.lock` files unless delete permission is granted.
  Give him the exact `git add / commit / push` commands instead.

## Repository map

| Path | What it is |
|---|---|
| `index.html` | The whole app: HTML, CSS and one inline script (no bundler, no framework) |
| `kokoro-core.js` | Text to phonemes to tokens to audio, using ONNX Runtime Web (ES module) |
| `tts-worker.js` | Module worker wrapping `kokoro-core.js`; the page runs 1 or 2 of them |
| `sw.js` | Service worker: caches the app shell so it opens offline (not the model) |
| `manifest.webmanifest`, `*.png` | Home Screen install: name, icons, theme colour `#ffd60a` |
| `lib/` | Vendored libraries: `ort.wasm.min.js` + `ort-wasm-simd-threaded.{js,wasm}` (onnxruntime-web 1.20.1), `phonemizer.js` (1.2.1, eSpeak NG), `pdf.min.js` + `pdf.worker.min.js` (pdfjs-dist 3.11.174) |
| `model/kokoro-int8.part0-3.wasm` | Kokoro v1.0 int8 ONNX model (92,361,271 bytes) in 4 parts |
| `voices/*.wasm` | 28 English voices (af_, am_, bf_, bm_), float32 [510, 256] each |
| `tools/pdf2audiobook.py` | Mac converter, PDF or EPUB to `.m4b` (see below). Not deployed |
| `tools/README.md` | How to run the converter |
| `.github/workflows/deploy.yml` | CI/CD to GitHub Pages |

### Why model and voice files end in `.wasm`

The Claude artifact host refuses `.bin`, so each binary is wrapped as a valid WebAssembly module
holding one custom section named `data`. `payload()` and `unwrapBlob()` in `index.html` strip the
header. Keep this format: it works on both hosts. To rebuild, wrap the raw bytes as
`\0asm` + version 1 + section id 0 + LEB128 size + LEB128 name length + `data` + bytes.

### Model details

- Source: `kokoro-v1.0.int8.onnx` from github.com/thewh1teagle/kokoro-onnx releases (model-files-v1.0).
  Inputs `tokens` (int64 [1, n+2], padded with 0 at both ends), `style` (float32 [1, 256], the row
  `min(n, 509)` of the voice array), `speed` (float32 [1]). Output `audio`, 24 kHz.
- int8 was chosen over fp32 for memory: in the browser (single-thread WASM) speed is about the same.
- Multi-threaded WASM is off: neither host sends cross-origin isolation headers (see the backlog for an idea).
- Text normalisation and phoneme fixes in `kokoro-core.js` are ported from kokoro-js (Apache 2.0).
  The vocab is embedded there.

## How the app works (`index.html`)

Script sections, in order: helpers, storage, settings, sample book, PDF extraction, figures in a PDF,
pictures, clean-up, EPUB books, sentences, library, voice engine, spoken parts, playback queue, iPhone voice fallback, transport, audiobooks,
reader, now playing, bookmarks, sleep timer, sheets, import, events, boot. The whole script sits
in one `{ }` block; `window.KR_TEST` exposes `cur`, `playing`, `blocks`, `said`,
`pics` and more for tests only.

**Storage (keep keys and shapes compatible, people have data saved):**
- IndexedDB `kokoro-reader` v1, stores `meta`, `raw`, `files` (with in-memory fallback).
  - `meta[id]`: `{id, title, pages, added, opened?, cover (JPEG data URL), chars, n (sentences), audio?, voice?, dur?, epub?, author?, pics? (how many)}`
  - `raw[id]`: PDF books: per page `{w, h, l: [[text, x, yFromTop, fontSize, width], ...], i?, x?}`
    (`i` figures as `[x0, y0, x1, y1, picture]`, `x` numbers of the lines that belong to a figure and are not read).
    EPUB books: `{v: 1, b: [[kind, page, text, flags, name, before?, after?], ...]}` (`before` and `after`: picture numbers; flags 1 note, 2 contents or index, 4 starts a chapter;
    U+E000 to U+E001 in the text wrap a note number). Audiobooks: the sync `blocks` array (below), or with
    pictures `{v: 2, b: blocks, pics, at}` (`at`: where the pictures start in the audio file).
  - `files`: `model:kokoro-int8-v2` (ArrayBuffer, exactly 92,361,271 bytes), `voice:<id>` (ArrayBuffer),
    `audio:<bookId>` (Blob), `say:<bookId>` (list of saved parts `[id, samples, [starts], [sentence keys]]`),
    `say:<bookId>:<id>` (their sound, ArrayBuffer made by `pack()`), `pics:<bookId>` (table of pictures) and
    `pic:<bookId>:<n>` (ArrayBuffer each; not Blobs, which Safari cannot keep in a private window). Older versions saved the model as a Blob under `model:kokoro-int8-v1`;
    `storedModel()` moves a good one over and deletes the old key.
  - Model safety (added after an iPhone "protobuf parsing failed" error): `fetchModel()` writes the
    four parts straight into one buffer with `cache: 'no-store'` and throws if any part is cut off;
    `modelOk()` checks the size and the ONNX first byte (8) before saving or using; a saved copy the
    engine cannot read is deleted, and tapping Download voice fetches a fresh one. Never reuse a
    saved model without these checks.
- localStorage: `kr.set` (settings), `kr.eng2` (two engines switched on once), `kr.rtf` (measured speed), `kr.pos.<bookId>` = `{i, p, snip, t}`, `kr.last`, `kr.view`,
  `kr.filt` (library tab: all, pdf, audio), `kr.bm.<bookId>` = bookmarks `[{i, p, snip, t}]`
  (removed with the book).
  Position is restored by sentence index, falling back to the `snip` text if the text changed.

**PDF pipeline:** `linesOf()` (pdf.js items to lines, drops rotated text and raised footnote
markers) then `clean()` (running headers and footers repeated on nearby pages, page numbers,
footnotes, citations `[12]`, contents dot leaders, drop caps, hyphen rejoin using a word list of
the whole book, paragraph rebuild, headings by font size) then `split()` (Intl.Segmenter
sentences, long ones chunked under 260 chars) then rendered as `<span class="s" data-i>`.

**EPUB pipeline:** `importBook()` looks at the first bytes (PDF, zip or m4b). `readEpub()` has a small zip
reader (`DecompressionStream`, iOS 16.4+, no library), reads the OPF spine in order and turns each page into
blocks with `epubPage()`. `epubFinish()` then uses the book's contents list (nav or NCX): every entry gets a
heading (plain title paragraphs become headings, picture titles are filled in), `m` marks chapters
(`epubMajors()`: top level, plus entries inside parts), and contents lists, indexes and notes get flags.
Everything is saved; `cleanEpub()` applies the switches (`fn`, `cite`, `toc`) when a book opens. Pages do not
exist in an EPUB, so one page is about 1,800 letters. DRM books are refused with a clear message.
**The converter has the same rules in Python (`epub_page`, `epub_finish`, ...). Change both together.** Check:
run `KR_TEST.readEpub(file)` and `read_epub(path)` on the same books and compare the blocks; they matched on
all of the IDPF sample books (github.com/IDPF/epub3-samples, release 20230704) and on hand-made EPUB 2 files.

**Pictures (added 2026-12-25):** shown at their place in the text, never read aloud. Switch: Show pictures
(`set.pics`; books added while it is off are saved without pictures). Books added before this have none until added again.
- Table row: `[start, length, width, height, width on screen, type, description]` (`picBox()`; the reader uses
  `picSrc`: `{t, id}`, or `{t, b, at}` for an audiobook, whose pictures stay inside the audio file). In `B` a picture is `{k: 'i', n}` without sentences, so sentence numbers do not change.
- EPUB: `epubPage()` notes every image; `epubFinish()` ties it to the paragraph after it in the same file, or the one before.
  Left out: the cover, anything under 40 px, files used more than 3 times (ornaments), drawings made of inline SVG shapes.
- PDF: `marksOf()` lists what pdf.js paints (images, paths, clips) and `findFigures()` groups marks that touch and decides
  what is a figure: not page backgrounds, scans, marks at the same spot on 3 or more pages, tables or boxes with running text.
  Axis names and labels next to a drawing are added to it. Text inside a figure is not read (`pg.x`), even with pictures off.
  The area is then drawn from the page. `clean()` puts it before its caption, else after the paragraph above it.
  pdf.js 3.11 does not count curves in a path's own box, so `marksOf()` measures paths itself.
- **The converter has the same rules in Python (`marks_reader`, `find_figures`, `Pictures`). Change both together**, then compare
  `KR_TEST.book.raw` with `extract()` on a few PDFs: the boxes matched within a few points on 7 test files.
- Reader: `picEye` (IntersectionObserver) loads pictures near the screen and lets the others go. `#pv` is the full-screen view.

**Playback (Kokoro), rebuilt 2026-12-25 at the owner's request:** bigger chunks, two engines, a saved Heart voice, getting minutes ready.
- A *part* is up to about 250 letters spoken together (`PER`; 110 when nothing is ready, so the voice starts sooner). It joins
  sentences and short paragraphs, never headings. Longer parts were not faster: 57 letters 0.38x, 118 0.42x, 245 0.42x,
  319 0.44x, 499 0.41x (one engine, desktop Chrome), and they need more memory.
- `speakTogether()` in `kokoro-core.js` also returns where each sentence starts: `starts()` picks the pause closest to where the
  sentence should start, going by the number of sounds before it.
- `SAY` lists the parts of the open book and voice; `SAY.ix` finds a sentence by its text (`keyOfText`), so nothing is converted
  twice, whatever the settings. Only `af_heart` (`KEEP`) is written to the phone; other voices stay in memory (45 minutes at most).
- Sound format: `pack()` (kokoro-core.js) and `unpack()` (index.html), 4 bits a sample, 45 MB an hour, noise about 36 dB below the
  voice. It needs no browser support. If it ever changes, use a new key instead of `say:`, because people have parts saved.
- The voice is always made at speed 1; `playbackRate` changes the speed.
- `makeReel()` joins the parts that are ready into one WAV (40 s for a quick start, then up to 5 minutes, the next one is made 30 s
  before the end), so playback needs no page code between sentences. `reelSync()` moves the highlight.
- `pump()` and `nextJob()` give the engines the next missing sentences: up to 30 minutes ahead while playing, 2 minutes while paused.
  If playback catches up, it waits for 20 s of sound (`cushion`) before going on.
- Getting ready (`PREP`, `readySheet()`): 5, 10, 15 minutes or chapters. `askReady()` offers it once for each book when the
  phone converts slower than it reads and less than 45 s are ready. Also in the player (pill above the buttons) and in Settings.
  The screen is kept awake meanwhile (Wake Lock), because iOS stops the page when the phone is locked and nothing plays.
- Chapters (`S[i].c`): marked in the EPUB contents list, else headings like "Chapter 3" (`MAJOR`), else every heading.
- iOS needs the first `play()` inside a tap, so `play()` starts a `SILENT` clip first. Fallback engine: `speechSynthesis`.

**Audiobooks:** `readM4b()` walks `moov/udta/meta/ilst` for the `©lyr` tag (sync JSON) and `covr`
(cover). The whole book plays from one audio element; `audSync()` maps `currentTime` to the
sentence. Sync JSON written by the converter:
`{kokoroReader: 1, title, author, voice, pages, duration (ms), blocks: [[kind "h"|"p", page (1-based), [[sentence, startMs], ...]], ...]}`
With pictures it also has `pics: [[block, 0 before it or 1 after it, page, start, length, width, height, width on screen, type,
description], ...]`; the picture bytes are in a last top-level box `uuid` named `KokoroReaderPics`, which other players skip.
An app that edits the file's tags may drop that box; the book then plays without pictures.

**Reading position:** `toReading()` keeps the current sentence at `READ_LINE = 0.2` of the
scroll area height (near the top, as the owner asked). Off-screen pages only have estimated heights
(`content-visibility`), so after a long jump it measures again for a few frames until it is in place.
"Back to reading position" shows when the sentence has left the screen, or at the first scroll while playing.

**Design (redesign of 2026-12-21, approved by the owner):** Apple Books / Music style. System font for
UI, Literata for book text, yellow `#ffd60a` accent, highlighter `--hi`, light and dark via
`light-dark()` tokens in `:root` and `data-theme`. Screens:
- Library: large title, round + button (opens the Add a book sheet: Book (PDF or EPUB) or Audiobook .m4b),
  voice status pill or download card, Continue card for `kr.last`, filter tabs, 3-column shelf.
  Books without a cover image get a typographic cover coloured from the title (`coverColor()`);
  audiobooks with a cover get a headphones badge.
- Reader: top bar (back, chapter and page, contents, settings), thin progress line, floating mini
  player (tap to open Now playing).
- Now playing (`#np`): big cover on a deep shade of the cover colour, chapter, current sentence,
  seek slider, transport, and Speed, Voice, Sleep, Bookmark buttons.
- Sheets: Reading settings (grouped lists, voice grades, top voices with "All 28 voices"), Contents
  (go to page, bookmarks, sections), Sleep timer (15/30/45/60 min or end of chapter).
The design demo is a Claude Design canvas: https://claude.ai/artifact/QLGsGoE2xsFRbJggPq4FNe

## Deploy

- GitHub repo `m4d4ni/kokoro-reader` (SHA-1 object format; a SHA-256 repo could not accept pushes).
- `deploy.yml` on push to `main`: syntax-checks the JS, stamps `sw.js` cache name
  `kokoro-reader-v1` with the commit SHA (so phones pick up new files), copies only
  `index.html *.js *.png manifest.webmanifest lib model voices` to `_site`, deploys to Pages.
  Pages source must be "GitHub Actions". Pushes that only touch `tools/**` are ignored.
- Public site: https://m4d4ni.github.io/kokoro-reader/ (installed on the iPhone via Add to Home Screen).
- Large pushes over HTTPS need `git config http.postBuffer 524288000` (already set in this clone).
- A separate copy also lives as a Claude artifact (claude.ai/artifact/XGyZ6cH2pMVdyxB2GRtmwr).
  The repository is the source of truth.

## Converter: `tools/pdf2audiobook.py`

Run with uv (inline script metadata, Python 3.13): `uv run tools/pdf2audiobook.py "Book.pdf"`.
Options: `--text-only`, `--preview`, `--voice`, `--speed`, `--pages 9-310` (PDF),
`--chapters 3-14`, `--no-pictures`, `--engine kokoro|fish`,
`--ref-audio` + `--ref-text`, `--keep-headers/--keep-page-numbers/--keep-footnotes/--keep-citations`,
`--list-voices`, `--bitrate`.

- EPUB: see the EPUB pipeline above; chapters come from the book's contents list. Also reads unpacked
  `.epub` folders. PDF: extraction with PyMuPDF; the same clean-up rules as the app, plus newer ones (below).
- Chapters: if 3 or more headings look like CHAPTER/PART/Introduction/Notes etc. (`MAJOR`), only
  those start chapters; other headings stay inside. Contents and index are always skipped, and
  notes/bibliography are skipped unless footnotes are kept. Tiny sections merge into the next.
- Speech in groups of up to ~360 chars (fewer model calls); sentence times are shared out by
  spoken length. Chapter WAVs and timelines are cached in `.<name>.audiobook-work/` so a stopped
  run resumes. Packaging: ffmpeg (system one if present, `aac_at` on macOS, else imageio-ffmpeg),
  `.m4b` with chapters, cover from page 1, sync JSON in the `lyrics` tag.
- Engines: `kokoro` uses kokoro-onnx with the fp32 model from the same GitHub release, cached in
  `~/.cache/kokoro-audiobook`. `fish` uses mlx-speech `fish-s2-pro` (8-bit MLX, about 6.7 GB in
  the Hugging Face cache) and clones a reference voice: by default a short Kokoro clip of `--voice`.
- Pin: `tokenizers>=0.22.2,<1.0`. tokenizers 1.0 removed `Tokenizer.token_to_id`, which mlx-speech
  0.6.0 needs. Remove the pin only after mlx-speech supports 1.0.
- `.gitignore` keeps PDFs, `.m4b`, `.txt` (except README.txt) and work folders out of git.
  Never commit the owner's books.

## Releases and the offline cache (read before changing any .js file)

- An iPhone once ran a new `index.html` with an old `tts-worker.js` kept by the offline cache
  (error `m.blob.arrayBuffer`). Cause: GitHub Pages lets browsers cache files for 10 minutes, and
  the old `sw.js` saved files with `addAll()` from that HTTP cache, so a release saved stale code.
- Now: the page opens `tts-worker.js?v=CODE_V`, and the worker imports `kokoro-core.js` with the same
  `?v=`. Raise `CODE_V` in `index.html` whenever `tts-worker.js` or `kokoro-core.js` changes.
- `sw.js`: install uses `cache: 'reload'`; the app's own code (`index.html`, `kokoro-core.js`,
  `tts-worker.js`, manifest) is network first with the saved copy as the offline fallback
  (`ignoreSearch`); `lib/`, icons and voices are cache first; `model/` is never touched.
- To test an update the way a phone sees it, serve the folder with `Cache-Control: max-age=600`,
  open the old release in a persistent Chrome profile, swap in the new files, reload once and start
  the voice. Test in WebKit too (`apt-get install webkit2gtk-driver`, Selenium `webdriver.WebKitGTK`
  under `xvfb-run`); each WebKit session starts empty, so download the voice in the same session.

## Safari notes and diagnostics

- Safari 26.4 has no `ReadableStream[Symbol.asyncIterator]`; `lib/phonemizer.js` uses `for await` on a
  stream while unpacking eSpeak, so in Safari it failed silently and every sentence hung. `tts-worker.js`
  adds that piece before importing the core. The worker's `init` also runs `checkText()` (20 s limit),
  so the engine never reports ready unless text can be turned into sounds.
- Chrome and Linux WebKit both have the feature, so they hid the bug. To act like Safari in a test,
  prepend `delete ReadableStream.prototype[Symbol.asyncIterator];` to the worker (Playwright route).
- Settings, Diagnostics: a log of engine and player steps (`log()` in index.html) with a Copy button.
  `?nosw` in the address turns offline mode off for testing. A watchdog restarts an engine that gives
  no answer for 3 minutes (one engine after that) and shows an error after 3 tries.

## Status and backlog (as of 2026-12-25)

- The owner reported "some bugs" in the app that he will describe later. Ask him for them first.
- New UI, sleep timer and bookmarks were built and tested in headless Chrome (light and dark, PDF,
  audiobook, Kokoro playback) but not yet tried by the owner on his iPhone.
- Fish engine: batching (`--batch`, class `BatchFish`) gave 5.3x real time at 16 against 1.08x one at a
  time on the owner's 24 GB M5, and he found the sound just as good (`tools/fish_speed_test.py`). A full book
  with it is not confirmed yet. `BatchFish` uses inner parts of mlx-speech, so its version is pinned (0.6.0).
- WebGPU was tried (December 2026) and dropped by the owner: about 4x real time on one short sentence, but Safari ran out of
  graphics memory after a few sentences, on the iPhone and on the Mac. The test page is in the git history (`gpu-test/`).
- Speed on the owner's iPhone: about 0.45x with 1 engine and 0.7x with 2. Untried idea to get above 1x: several threads inside
  one engine. That needs cross-origin isolation, which `sw.js` could switch on by adding COOP and COEP headers.
- Port the converter's newer clean-up to `clean()` in `index.html`: chapter-level grouping
  (`MAJOR`), joining heading words on one baseline, upper-case hyphen rejoin, `Chapter I: Title`
  labels, skipping contents and index.
- Playback idea (not built): compress the saved voice with WebCodecs AAC (Safari 26 and newer), about 25 MB an hour.
- Candidate better voices for the converter: Breeze TTS 2 (top open model, needs MLX weights),
  Step Audio EditX, Voxtral TTS.

## Testing

- Serve locally: `python3 -m http.server 8765` in the repo, open http://localhost:8765/.
- Headless check: Chrome with `--autoplay-policy=no-user-gesture-required` via Playwright; import a
  PDF with `set_input_files('#file', ...)` or an audiobook with `#afile`, then check `.s.on` moves.
  The inputs are hidden; the + button opens a sheet with labels for them.
- Syntax: the same checks as CI (`node --check` on `.mjs` copies of the module files, and
  `new Function()` on the inline script).
- Converter: `--text-only` and read the `.txt` before any long run.
