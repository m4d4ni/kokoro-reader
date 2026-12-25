# pdf2audiobook

Turns a PDF or EPUB book into an audiobook (`.m4b` with chapters) on your Mac. The file also carries the
text timings, so Kokoro Reader can highlight each sentence while it plays (Import audiobook).

This folder is kept in the repository but is not published to the website: the deploy workflow
copies only the app's own files.

## Use

Install uv once: `brew install uv`. Then, from any folder:

```
uv run tools/pdf2audiobook.py "My Book.pdf" --text-only      # check the cleaned text first
uv run tools/pdf2audiobook.py "My Book.pdf" --preview        # first ~3 minutes
uv run tools/pdf2audiobook.py "My Book.pdf"                  # whole book, Kokoro voice af_heart
uv run tools/pdf2audiobook.py "My Book.pdf" --engine fish    # Fish Audio S2 Pro: more natural, slower
uv run tools/pdf2audiobook.py "My Book.pdf" --engine fish --batch 16   # how many passages to speak together
uv run tools/pdf2audiobook.py "My Book.epub"                 # EPUB works the same way
uv run tools/pdf2audiobook.py "My Book.epub" --no-pictures   # leave the pictures out
uv run tools/pdf2audiobook.py --list-voices
```

**EPUB or PDF?** Use the EPUB when you have both: its text is clean and its chapters are the real ones.
Contents lists, indexes and notes are left out (`--keep-footnotes` keeps the notes). Books with copy
protection (DRM), as sold by many stores, cannot be read.

**Pictures** are kept by default. They show at their place in the text when you play the file in Kokoro Reader, and
nothing in them is read aloud. Other players ignore them and only play the sound. An EPUB says where its pictures go.
In a PDF they have to be found on the page, so now and then one is missed or cut a little tight. `--no-pictures` leaves
them all out and makes a smaller file.

`--text-only` also prints the numbered chapter list. `--chapters 3-14` then makes only those chapters.
`--pages` is for PDF files.

Useful options: `--voice bm_george`, `--speed 1.1`, `--pages 9-310`,
`--ref-audio voice.wav --ref-text "exact words"` (fish engine: use any narrator voice).

`--batch N` (fish engine) speaks N passages together on one copy of the model. Default: 16 on a Mac with
24 GB of memory or more, otherwise 8. Measured on a 24 GB M5: one at a time 1.08x real time, 4: 2.8x, 8: 4.1x
(9.6 GB), 16: 5.3x (11 GB). Two separate copies in parallel were slower (0.46x). `fish_speed_test.py`
repeats that test.

If a run stops, run the same command again: finished chapters are kept.
