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

Then put a `.env` in the project root (has secrets, **don't commit**):
```
BASE_URL=<OpenAI-compatible endpoint, e.g. local llama.cpp>
API_KEY=<key>
MODEL=<model name>
```
Environment variables win over `.env`. See [.env.example](.env.example) for every setting.

With `mark --retrieve`, embedding and rerank can use their own endpoint: `EMBED_MODEL` / `EMBED_BASE_URL` / `EMBED_API_KEY` and `RERANK_MODEL` / `RERANK_BASE_URL` / `RERANK_API_KEY`. An empty URL or key falls back to `BASE_URL` / `API_KEY` (so the chat key is sent to that server too; set both when the server differs).

## Prepare inputs (optional)
Starting from a clipped web article (Obsidian Web Clipper Markdown) whose "reference materials" list holds links:
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli prep \
  --clipping "dev/article.md" --out examples/myarticle
```
Writes `body.md` (frontmatter, title, date, intro and the link list removed), `refs/rN_<host or youtube_id>.md` (YouTube links → captions, other links → main page text) and `sources.json` (id → title, url, status). Failed downloads are listed and exit code is `1`; add those references to `refs/` by hand. Downloaded text is not cleaned beyond tag removal, check it before `mark`. `--no-download` writes `body.md` only.

`--browser` downloads with a Playwright-controlled Chromium instead (needs `python -m playwright install chromium` once; add `--headed` to see the window). Web pages are rendered with JavaScript before the text is taken; YouTube reads the page's transcript panel first and falls back to the caption API (which is often blocked by IP).

**Unusable references.** A reference with less than 500 characters (`--min-ref-chars`) or that looks like a bot-check / login / error page is treated as a failed download: `prep` does not save it, and `mark` skips it in the comparison. Both print the URL to fetch by hand and write `manual_refs.md` (`mark` finds the URL through the `sources.json` next to `refs/`). Save the text as `refs/<id>.md` and run again. `mark` exits `1` when it skipped any, because claims those references support show `[No source]`.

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
| `--refs` | Folder of reference `.txt` / `.md` files (file name = source id). Prepare the text yourself |
| `--out` | Output folder |
| `--model` | Override `MODEL` |
| `--base-url`, `--api-key` | Override `BASE_URL` / `API_KEY` for the LLM |
| `--embed-base-url`, `--embed-api-key` | With `--retrieve`: override `EMBED_BASE_URL` / `EMBED_API_KEY` |
| `--rerank-base-url`, `--rerank-api-key` | With `--retrieve`: override `RERANK_BASE_URL` / `RERANK_API_KEY` |
| `--max-chars` | Split a reference into chunks above this length (default 30000) |
| `--retrieve` / `--no-retrieve` | Default `--retrieve`: all references are cut into passages (`--passage-chars` 800, `--passage-overlap` 200) and embedded into one vector index saved in `<cache-dir>/index/` (not rebuilt while the references and embedding settings stay the same); each sentence is searched against it by cosine similarity (`--recall-k` 60 passages), and the LLM is asked once per (sentence, source that owns a recalled passage), seeing the best `--top-k` 16 passages plus `--pad` 200 characters of context. Needs `EMBED_MODEL`. `--no-retrieve` reads every reference in full instead (finds more, costs about 6x the tokens) |
| `--batch-size` | With `--no-retrieve` only. Sentences per call (default 1: each sentence is asked alone, which finds more sources; it relies on the server caching the shared source prefix, otherwise use 5) |
| `--retries` | Retry count |
| `--thinking` | Let a model with a reasoning mode (e.g. gemma-4-it) think before answering. Off by default: much slower and many more output tokens. Answers are requested as JSON Schema (`response_format: json_schema`), so the server must support it or ignore it |
| `--no-cache`, `--cache-dir` | LLM, embedding and rerank responses are cached in `out/.cache/` (sqlite) and reused when the same request comes again; `--no-cache` always asks the servers (e.g. to measure run-to-run variance). Delete the folder any time to start over |

The run prints its cost (verifier calls, wall time, requests, cache hits, tokens); the same numbers are in `meta.elapsed_s` / `meta.usage` of `annotations.json`. A cache hit counts the tokens and latency of the original call.

Exit codes: `0` ok, `1` some calls failed (results written but incomplete), `2` couldn't run (nothing written).

## Output
- `out/.../annotated.md`: your article plus `[Source: id]` / `[Partial: id]` / `[No source]` after each paragraph. `[No source]` doesn't mean it's wrong.
- `out/.../annotations.json`: per-sentence details.

## Evaluate against a golden set
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli eval   --annotations out/shopify/annotations.json --golden examples/shopify/golden.json
```
Needs no LLM. Labels follow `golden.single.csv` (full = one passage alone supports the sentence). Besides precision / recall per source id it prints the strict score (source **and** passage right), the citation hit rate, quote overlap in characters, and for `--retrieve` runs how many gold passages the judge was shown. Each misjudged sentence goes to `errors.csv` (next to `annotations.json`, or `--errors`) with a category: `wrong_passage`, `wrong_source`, `false_positive`, `missed_retrieval`, `over_strict`, `missed_judgement`. `--gold <label sheet.csv>` still works for hand-filled sheets.

To tune retrieval without the LLM, `probe` tries every combination of the comma-separated values and prints the share of golden quotes the judge would see and how much text it would read:
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli probe   --body examples/figma/body.md --refs examples/figma/refs --golden examples/figma/golden.json   --passage-chars 500,1000 --top-refs 1,2,all --top-k 1,3,5 --pad 100,300
```

## Viewer
A single-file HTML viewer for `annotated.md`, in [viewer/](viewer/). Needs Node.js.

```bash
cd viewer
npm install   # once
npm run build # writes dist/index.html
```
Open `viewer/dist/index.html` in a browser. Data is embedded at build time, so the page loads nothing else; after changing any `annotated.md`, build again.

Which documents go in is set by `names` in [viewer/docs.config.json](viewer/docs.config.json). Each name needs `out/<name>/annotated.md` (the output of `mark`), otherwise the build fails.

```json
{ "names": ["coreweave", "shopify", "figma"] }
```

Also: `npm run typecheck`, `npm test`.

## Dev checks
```bash
export PYTHONUTF8=1
python -m ruff check src tests ; python -m mypy
PYTHONPATH=src lint-imports
python -m pytest -q
```
