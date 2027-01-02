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
| `--graph` | Off by default. A knowledge graph of the references also votes on which passages the LLM reads; no extra model calls. Did not help on top of a reranker, see [docs/graph.md](docs/graph.md) |
| `--triples` | Off by default. `triples.jsonl` written by `triples`: passages stating facts close to those of the sentence also get a vote; one more LLM call per sentence. On the one article tried, more cited passages reach the LLM but final recall and precision stay the same |
| `--graphify` | Off by default. `graph.json` built by graphify (see below), which votes too; no extra LLM calls. Did not help: the best weight found was 0, so `--graphify-weight` defaults to 0.05 (the reranker counts 1) |
| `--graph-weight` | Default 1. What the `--graph` vote counts next to the reranker; 0.25 did slightly better, within chance |
| `--max-quotes` | Default 1: the LLM cites its best passage per sentence and reference. Higher lets it cite several; on the one article tried, precision fell (.56 to .46 with 3) and recall hardly moved |
| `--thinking` | Let a reasoning model think first (much slower) |
| `--no-cache` | LLM, embedding and rerank responses are cached in `out/.cache/`; this always asks the servers |

Retrieval tuning (`--passage-chars`, `--top-k`, `--recall-k`, `--pad`, …), `--batch-size`, `--max-chars`, `--retries` and per-service endpoint overrides: see `mark --help`.

The run prints its cost (calls, time, tokens), also saved in `meta` of `annotations.json`.

Exit codes: `0` ok, `1` some calls failed or references were skipped (results incomplete), `2` couldn't run.

`graph --refs <folder> --out graph.json --query "<statement>"` saves that graph and prints the passages it finds (no server needed; reads only `R*.md`). `triples --refs <folder> --out triples.jsonl` first lets the LLM extract (subject, relation, object) triples, one request at a time and resumable; pass the file to `graph`, `probe` or `mark` with `--triples`. `--detailed` replaces pronouns by names and adds metric, period, kind and speaker; it was not reliably better ([docs/graph.md](docs/graph.md), section 6). Periods need the date of the reference: it is read from the heading or title, or from `as_of` (e.g. `"2026-09"`) of its entry in `sources.json`.

For `--graphify`, cut the references into files that say where they come from, then let [graphify](https://github.com/Graphify-Labs/graphify) (`uv pip install "graphifyy[openai]"`) build the graph with the local model set in [.graphify/providers.json](.graphify/providers.json):
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli graphify-corpus \
  --refs examples/figma/refs --out out/graphify_gemma/figma/corpus
PYTHONUTF8=1 GRAPHIFY_ALLOW_LOCAL_PROVIDERS=1 GRAPHIFY_GEMMA_KEY=local \
  graphify extract out/graphify_gemma/figma/corpus --backend gemma --no-gitignore \
  --token-budget 800 --max-concurrency 2 --no-cluster --out out/graphify_gemma/figma
```
Then pass `out/graphify_gemma/figma/graphify-out/graph.json`. Run it from the project root. For neutrino-2 use `--backend neutrino2` and `GRAPHIFY_NEUTRINO_KEY=local`. `scripts/tune_votes.py` tunes the weights against the golden sets.

## Output
- `annotated.md`: your article plus `[Source: id]` / `[Partial: id]` / `[No source]` after each paragraph. `[No source]` doesn't mean it's wrong.
- `annotations.json`: per-sentence details.

## Evaluate against a golden set
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli eval \
  --annotations out/shopify/annotations.json --golden examples/shopify/golden.json
```
No LLM needed. Prints recall (sentences with at least one golden citation found / all sentences with a golden citation) and precision (golden citations found / citations the system made). Found: for that very sentence, the right source and a quote (full or partial) that overlaps the golden passage; each quote counts for one citation. Sentences without a golden citation are ignored. Missed citations go to `errors.csv` with a category.

`compare` prints recall and precision of run B minus run A with a paired bootstrap 95% interval (paragraphs resampled 2,000 times), plus the cost of both. Repeat `--a` / `--b` / `--golden` once per article for per-article and overall results:
```bash
PYTHONUTF8=1 PYTHONPATH=src python -m factcheck.cli compare   --a out/old/annotations.json --b out/new/annotations.json --golden examples/shopify/golden.json
```
The rerank cache is keyed by model name: when the server puts another model behind the same name, change `RERANK_CACHE_TAG` (`EMBED_CACHE_TAG` for embeddings). `RERANK_PER_PASSAGE=1` makes rerank scores reproducible and cached per passage (slower).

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
