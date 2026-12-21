# pdf2audiobook

Turns a PDF book into an audiobook (`.m4b` with chapters) on your Mac. The file also carries the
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
uv run tools/pdf2audiobook.py --list-voices
```

Useful options: `--voice bm_george`, `--speed 1.1`, `--pages 9-310`,
`--ref-audio voice.wav --ref-text "exact words"` (fish engine: use any narrator voice).

If a run stops, run the same command again: finished chapters are kept.
