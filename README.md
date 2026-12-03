# Bones In The River

Tracing cite. Playing with [Bones In The River](https://www.youtube.com/watch?v=iOveXLWjpZE)

> Bones In The River·The Devil Inside
>
> Bones In The River


## Citation Source Marker

Give it an article and some reference docs. It marks, paragraph by paragraph, which reference (and which sentence) supports each claim.

> Not calibrated. Output is a suggestion, **review it yourself**.

## Install
Python >= 3.12.

```bash
uv sync
```

Create a `.env` in the project root (**don't commit**):
```
BASE_URL=<OpenAI-compatible endpoint, e.g. local llama.cpp>
API_KEY=<key>
MODEL=<model name>
EMBED_MODEL=<embedding model>   # needed by the default --retrieve
```
Environment variables win over `.env`. See [.env.example](.env.example) for every setting, including separate `EMBED_*` / `RERANK_*` endpoints (empty URL or key falls back to `BASE_URL` / `API_KEY`).

## Prepare inputs (optional)
From a clipped web article (Obsidian Web Clipper Markdown) whose "reference materials" list holds links:
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli prep \
  --clipping "dev/article.md" --out examples/myarticle
```
Writes `body.md`, `refs/rN_<host or youtube_id>.md` and `sources.json`. Add `--no-download` for `body.md` only, or `--browser` to download with Playwright Chromium (run `python -m playwright install chromium` once).

References that are too short (< 500 chars, `--min-ref-chars`) or look like a bot-check / login / error page count as failed: they are not saved, their URLs go to `manual_refs.md`, and the exit code is `1`. Save the text as `refs/<id>.md` by hand and run again. Downloaded text is only stripped of tags, so check it before `mark`.

## Run
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli mark \
  --body examples/shopify/body.md \
  --refs examples/shopify/refs \
  --out out/shopify
```

| Option | What it does |
|---|---|
| `--body` | The article (`.md` / `.txt`), paragraphs split by blank lines |
| `--refs` | Folder of reference `.txt` / `.md` files (file name = source id) |
| `--out` | Output folder |
| `--model`, `--base-url`, `--api-key` | Override `MODEL` / `BASE_URL` / `API_KEY` |
| `--retrieve` / `--no-retrieve` | Default `--retrieve`: references are embedded into a cached index, each sentence recalls its best passages, and the LLM judges only those. `--no-retrieve` reads every reference in full (finds more, about 6x the tokens) |
| `--thinking` | Let a reasoning model think first (much slower) |
| `--no-cache` | LLM, embedding and rerank responses are cached in `out/.cache/`; this always asks the servers |

Retrieval tuning (`--passage-chars`, `--top-k`, `--recall-k`, `--pad`, …), `--batch-size`, `--max-chars`, `--retries` and per-service endpoint overrides: see `mark --help`.

The run prints its cost (calls, time, tokens), also saved in `meta` of `annotations.json`.

Exit codes: `0` ok, `1` some calls failed or references were skipped (results incomplete), `2` couldn't run.

## Output
- `annotated.md`: your article plus `[Source: id]` / `[Partial: id]` / `[No source]` after each paragraph. `[No source]` doesn't mean it's wrong.
- `annotations.json`: per-sentence details.

## Evaluate against a golden set
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli eval \
  --annotations out/shopify/annotations.json --golden examples/shopify/golden.json
```
No LLM needed. Prints recall (golden citations found / all golden citations) and precision (golden citations found / citations the system made). Found: for that very sentence, the right source and a quote (full or partial) that overlaps the golden passage; each quote counts for one citation. Sentences without a golden citation are ignored. Missed citations go to `errors.csv` with a category.

To tune retrieval without the LLM, `probe` tries every combination of comma-separated values:
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli probe \
  --body examples/figma/body.md --refs examples/figma/refs --golden examples/figma/golden.json \
  --passage-chars 500,1000 --top-k 1,3,5 --pad 100,300
```

## Viewer
Single-file HTML viewer for `annotated.md` in [viewer/](viewer/) (needs Node.js):

```bash
cd viewer
npm install   # once
npm run build # writes dist/index.html
```
Documents are listed in `names` of [viewer/docs.config.json](viewer/docs.config.json); each needs `out/<name>/annotated.md`. Rebuild after any change.

## Dev checks
```bash
export PYTHONUTF8=1
python -m ruff check src tests ; python -m mypy
PYTHONPATH=src lint-imports
python -m pytest -q
```
