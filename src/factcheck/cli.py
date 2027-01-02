from __future__ import annotations

import itertools
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import typer

from .module.app.golden import golden_annotation
from .module.app.render import to_markdown
from .module.app.sheet import sample_meta, sheet_rows
from .module.app.text import parse_body
from .module.cite.annotate import annotate
from .module.cite.citations import CitationReport, check_same_article, score_citations
from .module.cite.compare import Comparison, Difference, compare
from .module.cite.evaluate import sentence_ids
from .module.cite.facts import article_title
from .module.cite.graph import KnowledgeGraph
from .module.cite.graphify import write_corpus
from .module.cite.index import passage_spans
from .module.cite.probe import NoLLM, score_plan
from .module.cite.retrieval import GRAPHIFY_WEIGHT, RetrievalVerifier
from .module.cite.staged import StagedVerifier
from .module.cite.triples import extract, read_triples, write_triples
from .module.cite.verifier import LLMVerifier, Verifier
from .module.models import Annotation, GoldSentence, RunMeta
from .module.refer.fetch import BrowserFetcher, FetchError
from .module.refer.io import (
    MIN_REF_CHARS,
    load_annotation,
    load_body,
    load_references,
    read_golden,
    screen_references,
    write_errors,
    write_label_sheet,
    write_manual_list,
    write_outputs,
    write_sample_meta,
)
from .module.refer.prep import prep
from .module.utils.cache import DEFAULT_CACHE_DIR, DiskCache
from .module.utils.embed import OpenAICompatEmbedder, make_reranker
from .module.utils.llm import LLMError, OpenAICompatClient

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def main() -> None:
    """Citation source marker: match the body against references and mark the source of each
    paragraph."""


@app.command()
def mark(
    body: Annotated[Path, typer.Option(help="Body file (Markdown / plain text)")],
    refs: Annotated[Path, typer.Option(help="Reference folder (one .txt / .md per reference)")],
    out: Annotated[Path, typer.Option(help="Output folder")] = Path("out"),
    env_file: Annotated[Path, typer.Option(help=".env containing BASE_URL, API_KEY, MODEL")] = Path(
        ".env"
    ),
    model: Annotated[str | None, typer.Option(help="Model name; defaults to MODEL in .env")] = None,
    base_url: Annotated[
        str | None, typer.Option(help="LLM endpoint; defaults to BASE_URL in .env")
    ] = None,
    api_key: Annotated[
        str | None, typer.Option(help="LLM API key; defaults to API_KEY in .env")
    ] = None,
    embed_base_url: Annotated[
        str | None,
        typer.Option(
            help="With --retrieve: embedding endpoint; defaults to EMBED_BASE_URL, BASE_URL"
        ),
    ] = None,
    embed_api_key: Annotated[
        str | None,
        typer.Option(help="With --retrieve: embedding key; defaults to EMBED_API_KEY, API_KEY"),
    ] = None,
    rerank_base_url: Annotated[
        str | None,
        typer.Option(
            help="With --retrieve: rerank endpoint; defaults to RERANK_BASE_URL, BASE_URL"
        ),
    ] = None,
    rerank_api_key: Annotated[
        str | None,
        typer.Option(help="With --retrieve: rerank key; defaults to RERANK_API_KEY, API_KEY"),
    ] = None,
    max_chars: Annotated[
        int, typer.Option(help="Split a reference into chunks only above this length")
    ] = 30_000,
    batch_size: Annotated[
        int,
        typer.Option(
            help="Sentences per call (1 asks about each sentence alone: best recall, needs a "
            "server that caches the shared source prefix)"
        ),
    ] = 1,
    retries: Annotated[int, typer.Option(help="Retries on malformed responses")] = 2,
    min_ref_chars: Annotated[
        int, typer.Option(help="Skip references with less text than this (failed downloads)")
    ] = MIN_REF_CHARS,
    retrieve: Annotated[
        bool,
        typer.Option(
            help="Cosine recall over a saved vector index picks the passages (and so the "
            "sources) the LLM reads for each sentence; needs EMBED_MODEL, uses RERANK_MODEL if "
            "set. --no-retrieve reads every reference in full instead (slower)"
        ),
    ] = True,
    staged: Annotated[
        bool,
        typer.Option(
            help="With --retrieve: one task per LLM call (locate unit numbers, split the "
            "sentence into claims, find evidence per claim) with checks in code in between, "
            "instead of one judge prompt"
        ),
    ] = False,
    staged_recheck: Annotated[
        bool,
        typer.Option(
            help="With --staged: split the sentence into claims and find evidence per claim; "
            "--no-staged-recheck keeps the single-prompt recheck"
        ),
    ] = True,
    passage_chars: Annotated[
        int, typer.Option(help="With --retrieve: size of an indexed passage in characters")
    ] = 800,
    passage_overlap: Annotated[
        int, typer.Option(help="With --retrieve: overlap of neighbouring passages")
    ] = 200,
    pad: Annotated[
        int, typer.Option(help="With --retrieve: context added around each recalled passage")
    ] = 200,
    embed_model: Annotated[
        str | None, typer.Option(help="With --retrieve: overrides EMBED_MODEL")
    ] = None,
    rerank_model: Annotated[
        str | None, typer.Option(help="With --retrieve: overrides RERANK_MODEL")
    ] = None,
    recall_k: Annotated[
        int | None,
        typer.Option(
            help="With --retrieve: passages recalled per sentence over ALL references "
            "(default: 120 with a rerank model, else 60)"
        ),
    ] = None,
    top_k: Annotated[
        int | None,
        typer.Option(
            help="With --retrieve: passages shown to the LLM per sentence and reference "
            "(default: 5 with a rerank model, else 16)"
        ),
    ] = None,
    min_score: Annotated[
        float | None,
        typer.Option(
            help="With --retrieve: skip the LLM when the best rerank score is below this "
            "(scores depend on the rerank model; tune it with eval)"
        ),
    ] = None,
    top_refs: Annotated[
        int | None,
        typer.Option(
            help="With --retrieve: judge each sentence only against the N references "
            "with the most similar passages (default: all)"
        ),
    ] = None,
    graph: Annotated[
        bool,
        typer.Option(
            help="With --retrieve: a knowledge graph of the references also votes on which "
            "passages the LLM reads (no extra model calls)"
        ),
    ] = False,
    triples: Annotated[
        Path | None,
        typer.Option(
            help="With --retrieve: triples.jsonl written by 'triples'. Passages stating facts "
            "close to those of the sentence get a vote too (one more LLM call per sentence)"
        ),
    ] = None,
    graphify: Annotated[
        Path | None,
        typer.Option(
            help="With --retrieve: graph.json graphify built from the 'graphify-corpus' folder; "
            "it votes on the passages too (no extra LLM calls)"
        ),
    ] = None,
    graph_weight: Annotated[
        float, typer.Option(min=0, help="What the --graph vote counts; the reranker counts 1")
    ] = 1.0,
    graphify_weight: Annotated[
        float, typer.Option(min=0, help="What the --graphify vote counts; the reranker counts 1")
    ] = GRAPHIFY_WEIGHT,
    max_quotes: Annotated[
        int,
        typer.Option(
            min=1, help="Passages the LLM may cite per sentence and reference (1: only the best)"
        ),
    ] = 1,
    workers: Annotated[int, typer.Option(help="With --retrieve: parallel sentences")] = 4,
    cache: Annotated[
        bool,
        typer.Option(
            help="Reuse LLM / embedding / rerank responses of earlier runs (--no-cache: always "
            "ask the servers, e.g. to measure run-to-run variance)"
        ),
    ] = True,
    cache_dir: Annotated[Path, typer.Option(help="Where the response caches live")] = (
        DEFAULT_CACHE_DIR
    ),
    window: Annotated[
        str | None,
        typer.Option(
            help="START:COUNT, e.g. 0:16: check only those sentences (numbered in body order); "
            "for tuning in small steps, see dev/next_marker.md"
        ),
    ] = None,
    thinking: Annotated[
        bool,
        typer.Option(
            help="Let models with a reasoning mode think before answering (much slower; off "
            "by default)"
        ),
    ] = False,
) -> None:
    if graph and not retrieve:
        raise typer.BadParameter("--graph needs --retrieve (the default)")
    if triples and not retrieve:
        raise typer.BadParameter("--triples needs --retrieve (the default)")
    if graphify and not retrieve:
        raise typer.BadParameter("--graphify needs --retrieve (the default)")
    if staged and not retrieve:
        raise typer.BadParameter("--staged needs --retrieve (the default)")
    if staged and max_quotes > 1:
        raise typer.BadParameter("--max-quotes only applies without --staged")
    if not staged_recheck and not staged:
        raise typer.BadParameter("--no-staged-recheck only applies with --staged")
    embedder: OpenAICompatEmbedder | None = None
    reranker = None
    try:
        llm_cache = DiskCache(cache_dir / "llm.sqlite3") if cache else None
        vector_cache = DiskCache(cache_dir / "embed.sqlite3") if cache else None
        client = OpenAICompatClient(
            model,
            env_file,
            base_url=base_url,
            api_key=api_key,
            cache=llm_cache,
            thinking=thinking,
        )
        verifier: Verifier
        if retrieve:
            reranker = make_reranker(
                rerank_model, env_file, rerank_base_url, rerank_api_key, cache=vector_cache
            )
            if reranker is None:
                typer.echo("No RERANK_MODEL: ranking by embedding similarity only", err=True)
            embedder = OpenAICompatEmbedder(
                embed_model,
                env_file,
                base_url=embed_base_url,
                api_key=embed_api_key,
                cache=vector_cache,
            )
            settings: dict[str, Any] = {
                "passage_chars": passage_chars,
                "passage_overlap": passage_overlap,
                "recall_k": recall_k,
                "top_k": top_k,
                "pad": pad,
                "min_score": min_score,
                "top_refs": top_refs,
                "graph": graph,
                "triples": read_triples(triples) if triples else (),
                "title": article_title(load_body(body)) if triples else "",
                "graphify": graphify,
                "graph_weight": graph_weight,
                "graphify_weight": graphify_weight,
                "workers": workers,
                "retries": retries,
                "max_quotes": max_quotes,
                "index_dir": cache_dir / "index" if cache else None,
            }
            if staged:
                verifier = StagedVerifier(
                    client, embedder, reranker, split_recheck=staged_recheck, **settings
                )
            else:
                verifier = RetrievalVerifier(client, embedder, reranker, **settings)
        else:
            verifier = LLMVerifier(
                client,
                max_chars=max_chars,
                batch_size=batch_size,
                retries=retries,
                max_quotes=max_quotes,
            )
    except (LLMError, ImportError, ValueError, OSError, sqlite3.Error) as exc:
        typer.echo(f"Cannot create LLM backend: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    try:
        references, skipped = screen_references(load_references(refs), refs, min_ref_chars)
        if not references:
            raise ValueError("every reference looks like a failed download, nothing to compare")
        annotation = annotate(
            load_body(body),
            references,
            verifier,
            on_progress=lambda msg: typer.echo(msg, err=True),
            window=_window(window),
        )
    except (LLMError, ValueError, OSError) as exc:
        typer.echo(f"Run failed, no output written: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    usage = client.usage
    annotation.meta.usage = {
        "llm_requests": usage.calls,
        "llm_cache_hits": usage.cache_hits,
        "prompt_tokens": usage.prompt_tokens,
        "cached_prompt_tokens": usage.cached_prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "llm_seconds": round(usage.llm_seconds, 1),
    }
    if embedder is not None:
        annotation.meta.usage |= {
            "embed_requests": embedder.requests,
            "embed_cache_hits": embedder.cache_hits,
        }
    if reranker is not None:
        annotation.meta.usage |= {
            "rerank_requests": reranker.requests,
            "rerank_cache_hits": reranker.cache_hits,
            "rerank_documents": reranker.documents,
            "rerank_seconds": round(reranker.seconds, 1),
        }
    md_path, json_path = write_outputs(annotation, to_markdown(annotation), out)
    typer.echo(f"Wrote {md_path} and {json_path}")
    typer.echo(
        f"{annotation.meta.calls} verifier calls in {annotation.meta.elapsed_s}s; "
        + ", ".join(f"{k}={v:g}" for k, v in annotation.meta.usage.items())
    )
    manual_path = out / "manual_refs.md"
    write_manual_list(skipped, manual_path)
    for item in skipped:
        typer.echo(f"SKIPPED {item.id}: {item.reason}", err=True)
        typer.echo(f"  fetch by hand: {item.url or '(url unknown)'}", err=True)
    if skipped:
        typer.echo(
            f"WARNING: {len(skipped)} reference(s) skipped, so claims they support show "
            f'"no source"; list in {manual_path}',
            err=True,
        )
    if skipped and not annotation.meta.errors:
        raise typer.Exit(code=1)
    if annotation.meta.errors:
        typer.echo(
            f"WARNING: {len(annotation.meta.errors)} call(s) failed, result is incomplete: "
            "the failed parts were not checked, "
            'so "no source" does not mean nothing exists. See meta.errors in annotations.json.',
            err=True,
        )
        raise typer.Exit(code=1)


@app.command("prep")
def prep_command(
    clipping: Annotated[Path, typer.Option(help="Clipped article (Web Clipper Markdown)")],
    out: Annotated[Path, typer.Option(help="Output folder: body.md, refs/, sources.json")],
    download: Annotated[
        bool, typer.Option(help="Download the reference links (--no-download: body.md only)")
    ] = True,
    browser: Annotated[
        bool, typer.Option(help="Download with a Playwright-controlled Chromium")
    ] = False,
    headed: Annotated[
        bool, typer.Option(help="With --browser: show the browser window (to pass a consent page)")
    ] = False,
) -> None:
    """Convert a clipped article to body.md and download its reference links into refs/."""
    progress = lambda msg: typer.echo(msg, err=True)  # noqa: E731
    try:
        if browser and download:
            with BrowserFetcher(headless=not headed) as fetcher:
                clip, results = prep(clipping, out, fetcher, on_progress=progress)
        else:
            clip, results = prep(clipping, out, download=download, on_progress=progress)
    except FetchError as exc:  # only raised outside the per-reference loop: the browser itself
        typer.echo(f"Cannot download: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except OSError as exc:
        typer.echo(f"Cannot read or write files: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"Wrote {out / 'body.md'}")
    if not clip.refs:
        typer.echo("WARNING: no reference list found in the article; refs/ not created", err=True)
        raise typer.Exit(code=1)
    failed = [r for r in results if download and r.file is None]
    for r in failed:
        typer.echo(f"FAILED {r.url}: {r.error}", err=True)
    if failed:
        typer.echo(
            f"Fetch these by hand, save as refs/<id>.md ({out / 'manual_refs.md'}):", err=True
        )
        for r in failed:
            typer.echo(f"  {r.id}  {r.url}", err=True)
    done = sum(r.file is not None for r in results)
    typer.echo(f"Downloaded {done}/{len(results)} references; list in {out / 'sources.json'}")
    if failed:
        typer.echo(
            "Failed references must be added to refs/ by hand, or 'mark' will report "
            '"no source" for claims they support.',
            err=True,
        )
        raise typer.Exit(code=1)


@app.command()
def golden(
    example: Annotated[Path, typer.Option(help="Example folder holding body.md and golden.json")],
    out: Annotated[
        Path | None, typer.Option(help="Output folder (default: out/<example name>_golden)")
    ] = None,
) -> None:
    """Render a human golden.json as annotated.md, in the same format as 'mark' (for the viewer)."""
    out = out or Path("out") / f"{example.name}_golden"
    try:
        gold = json.loads((example / "golden.json").read_text(encoding="utf-8"))
        annotation = golden_annotation(load_body(example / "body.md"), gold)
    except (OSError, ValueError, KeyError) as exc:  # JSONDecodeError is a ValueError
        typer.echo(f"Cannot convert golden: {exc!r}", err=True)
        raise typer.Exit(code=2) from exc
    md_path, _ = write_outputs(annotation, to_markdown(annotation), out)
    typer.echo(f"Wrote {md_path}")


@app.command()
def sheet(
    annotations: Annotated[Path, typer.Option(help="annotations.json produced by mark")],
    out: Annotated[Path, typer.Option(help="Output path of the label sheet CSV")] = Path(
        "label_sheet.csv"
    ),
    n: Annotated[int, typer.Option(help="Number of sentences to sample")] = 30,
    seed: Annotated[int, typer.Option(help="Sampling random seed")] = 0,
    hints: Annotated[
        bool,
        typer.Option(help="Include system output (off by default to avoid anchoring annotators)"),
    ] = False,
) -> None:
    """Stratified-sample sentences into a label sheet.

    Annotators fill gold with full/partial/none and gold_refs with source ids.
    """
    annotation = load_annotation(annotations)
    meta_path = out.with_suffix(".strata.json")
    try:
        rows = sheet_rows(annotation, n=n, seed=seed, hints=hints)
        write_label_sheet(rows, out)
    except ValueError as exc:
        typer.echo(f"Cannot create label sheet: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    write_sample_meta(sample_meta(annotation, n=n, seed=seed), meta_path)
    typer.echo(
        f"Wrote {out} ({len(rows)} sentences; {'with' if hints else 'without'} system output)"
    )
    typer.echo(f"Sampling info (for weighting in eval --strata): {meta_path}")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


@app.command("eval")
def evaluate_command(
    annotations: Annotated[Path, typer.Option(help="annotations.json produced by mark")],
    golden_json: Annotated[Path, typer.Option("--golden", help="golden.json with verbatim quotes")],
    refs: Annotated[
        Path | None, typer.Option(help="Reference folder (default: next to golden.json)")
    ] = None,
    errors_csv: Annotated[
        Path | None,
        typer.Option(
            "--errors", help="Where to write errors.csv (default: next to annotations.json)"
        ),
    ] = None,
    min_precision: Annotated[float | None, typer.Option(help="Threshold: precision")] = None,
    min_recall: Annotated[float | None, typer.Option(help="Threshold: recall")] = None,
) -> None:
    """Recall: sentences with at least one golden citation found / all sentences golden.json has
    a citation for. Precision: golden citations found / quotes the system cited for them.
    Found: the right source AND a quote that overlaps the golden passage.

    With thresholds, pass/fail is decided (exit code 1 on failure).
    """
    annotation = load_annotation(annotations)
    meta = annotation.meta
    report = _score(annotation, _read_golden(golden_json, refs))
    typer.echo(
        f"Labeled {report.labeled} sentences; model {meta.model}, prompt {meta.prompt_version}"
    )
    typer.echo(
        f"Recall={_pct(report.recall)} "
        f"({report.sourced}/{report.labeled} sentences with a source), "
        f"precision={_pct(report.precision)} "
        f"({report.found}/{report.system_citations} system citations)"
    )
    path = errors_csv or annotations.parent / "errors.csv"
    write_errors([asdict(e) for e in report.errors], path)
    typer.echo(f"Wrote {len(report.errors)} missed citations to {path}")
    if cost := _cost(meta):
        typer.echo(f"Cost: {cost}")
    checks = (("precision", report.precision, min_precision), ("recall", report.recall, min_recall))
    failed = [
        name
        for name, value, floor in checks
        if floor is not None and (value is None or value < floor)
    ]
    if failed:
        typer.echo(f"Below threshold: {', '.join(failed)}", err=True)
        raise typer.Exit(code=1)


def _read_golden(path: Path, refs: Path | None) -> dict[str, GoldSentence]:
    try:
        return read_golden(path, refs or path.parent / "refs")
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(f"Cannot read golden: {exc!r}", err=True)
        raise typer.Exit(code=2) from exc


def _score(annotation: Annotation, golden: dict[str, GoldSentence]) -> CitationReport:
    try:
        check_same_article(annotation, golden)
    except ValueError as exc:
        typer.echo(f"Cannot score: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    shown = sentence_ids(annotation)  # a windowed run holds only some sentences
    golden = {sid: g for sid, g in golden.items() if sid in shown}
    unknown = {c.ref for g in golden.values() for c in g.citations} - set(annotation.meta.ref_ids)
    if unknown:
        typer.echo(f"golden cites unknown reference ids: {sorted(unknown)}", err=True)
        raise typer.Exit(code=2)
    return score_citations(annotation, golden)


def _cost(meta: RunMeta) -> str:
    """Empty if the run recorded none."""
    if meta.elapsed_s is None and not meta.usage:
        return ""
    return f"{meta.calls} verifier calls, {meta.elapsed_s}s; " + ", ".join(
        f"{k}={v:g}" for k, v in meta.usage.items()
    )


@app.command("compare")
def compare_command(
    a: Annotated[list[Path], typer.Option("--a", help="annotations.json of the baseline")],
    b: Annotated[list[Path], typer.Option("--b", help="annotations.json of the candidate")],
    golden_json: Annotated[list[Path], typer.Option("--golden", help="golden.json")],
    samples: Annotated[int, typer.Option(min=1, help="Bootstrap resamples")] = 2000,
    seed: Annotated[int, typer.Option(help="Bootstrap random seed")] = 0,
) -> None:
    """Recall and precision of run B minus run A, with a paired bootstrap 95% interval.

    Repeat --a / --b / --golden once per article, in the same order. Paragraphs are resampled
    within each article; the interval covers which paragraphs were picked, not the differences
    between repeated runs of the same settings.
    """
    if not len(a) == len(b) == len(golden_json):
        raise typer.BadParameter("give --a, --b and --golden the same number of times")
    runs: list[tuple[CitationReport, CitationReport]] = []
    for path_a, path_b, path_gold in zip(a, b, golden_json, strict=True):
        golden = _read_golden(path_gold, None)
        both = load_annotation(path_a), load_annotation(path_b)
        runs.append((_score(both[0], golden), _score(both[1], golden)))
        try:
            _echo_comparison(path_gold.parent.name, compare(runs[-1:], samples=samples, seed=seed))
        except ValueError as exc:
            typer.echo(f"Cannot compare {path_a} and {path_b}: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        for side, annotation in zip("AB", both, strict=True):
            if cost := _cost(annotation.meta):
                typer.echo(f"  cost {side}: {cost}")
    if len(runs) > 1:
        _echo_comparison("ALL", compare(runs, samples=samples, seed=seed))


FEW_PARAGRAPHS = 10  # fewer than this and resampling them says little


def _echo_comparison(name: str, result: Comparison) -> None:
    typer.echo(f"{name} ({result.paragraphs} paragraphs)")
    if result.fewest < FEW_PARAGRAPHS:
        typer.echo(f"  only {result.fewest} paragraphs in an article: intervals are unreliable")
    for metric, diff in (("recall", result.recall), ("precision", result.precision)):
        typer.echo(f"  {metric:<9} {_difference(diff)}")


def _difference(d: Difference) -> str:
    values = f"A={_three(d.a)} B={_three(d.b)}"
    if d.delta is None:
        return values
    interval = "n/a" if d.low is None or d.high is None else f"[{d.low:+.3f}, {d.high:+.3f}]"
    return f"{values} B-A={d.delta:+.3f} 95% CI {interval}"


def _three(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _window(text: str | None) -> tuple[int, int] | None:
    if text is None:
        return None
    try:
        start, count = (int(v) for v in text.split(":"))
    except ValueError as exc:
        raise typer.BadParameter("expected START:COUNT, e.g. 0:16") from exc
    if start < 0 or count < 1:
        raise typer.BadParameter("START must be >= 0 and COUNT >= 1")
    return start, count


def _ints(text: str) -> list[int | None]:
    """'1,2,all' -> [1, 2, None]."""
    return [None if v.strip() in ("all", "none") else int(v) for v in text.split(",")]


def _floats(text: str) -> list[float | None]:
    return [None if v.strip() == "none" else float(v) for v in text.split(",")]


GRAPH_REFS = "R*.md"


@app.command("graph")
def graph_command(
    refs: Annotated[Path, typer.Option(help=f"Reference folder; only {GRAPH_REFS} is read")],
    out: Annotated[Path, typer.Option(help="Output JSON (networkx node-link format)")],
    query: Annotated[
        str | None, typer.Option(help="Also print the passages the graph finds for this statement")
    ] = None,
    triples: Annotated[
        Path | None, typer.Option(help="Also add the triples.jsonl written by 'triples'")
    ] = None,
    top: Annotated[int, typer.Option(min=1, help="With --query: passages to print")] = 5,
    passage_chars: Annotated[int, typer.Option(help="Size of a passage in characters")] = 800,
    passage_overlap: Annotated[int, typer.Option(help="Overlap of neighbouring passages")] = 200,
) -> None:
    """Build the knowledge graph of the references (passages, terms, figures) and save it. Calls
    no server."""
    try:
        references, _ = screen_references(load_references(refs, GRAPH_REFS), refs, MIN_REF_CHARS)
        passages = [
            (r.id, a, b)
            for r in references
            for a, b in passage_spans(r.text, passage_chars, passage_overlap)
        ]
        built = KnowledgeGraph(references, passages, read_triples(triples) if triples else ())
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(built.to_json(), ensure_ascii=False), encoding="utf-8")
    except (OSError, ValueError) as exc:
        typer.echo(f"Cannot build the graph: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    size = built.graph
    typer.echo(
        f"Wrote {out}: {len(passages)} passages, {size.number_of_nodes() - len(passages)} terms, "
        f"{size.number_of_edges()} edges"
    )
    if query is None:
        return
    texts = {r.id: r.text for r in references}
    typer.echo(f"Terms: {', '.join(built.terms(query)) or 'none'}")
    ranked = sorted(built.rank(query).items(), key=lambda item: -item[1])[:top]
    for (ref, a, b), score in ranked:
        typer.echo(f"{score:.4f} {ref}[{a}:{b}] {' '.join(texts[ref][a:b].split())[:160]}")


@app.command("graphify-corpus")
def graphify_corpus_command(
    refs: Annotated[Path, typer.Option(help="Reference folder")],
    out: Annotated[Path, typer.Option(help="Output folder; must be empty or not exist")],
) -> None:
    """Cut the references into the small files graphify has to read for --graphify: their names say
    which part of the reference they hold. Calls no server."""
    try:
        references, _ = screen_references(load_references(refs), refs, MIN_REF_CHARS)
        written = write_corpus(references, out)
    except (OSError, ValueError) as exc:
        typer.echo(f"Cannot write the corpus: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"Wrote {written} pieces of {len(references)} references to {out}")


@app.command("triples")
def triples_command(
    refs: Annotated[Path, typer.Option(help=f"Reference folder; only {GRAPH_REFS} is read")],
    out: Annotated[Path, typer.Option(help="Output triples.jsonl")],
    env_file: Annotated[Path, typer.Option(help=".env containing BASE_URL, API_KEY, MODEL")] = Path(
        ".env"
    ),
    model: Annotated[str | None, typer.Option(help="Model name; defaults to MODEL")] = None,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Only the first N pieces, to try it out")
    ] = None,
    chunk_chars: Annotated[
        int, typer.Option(help="Characters per piece (one request each)")
    ] = 3000,
    detailed: Annotated[
        bool,
        typer.Option(
            help="Trial: names instead of pronouns, plus metric, time, kind (actual / guidance / "
            "opinion) and speaker of every fact"
        ),
    ] = False,
    cache_dir: Annotated[Path, typer.Option(help="LLM response cache")] = DEFAULT_CACHE_DIR,
) -> None:
    """Let the LLM extract (subject, relation, object) triples from the references, for --triples.

    One request at a time. Answers are cached, so running it again after a failure continues.
    """
    try:
        client = OpenAICompatClient(model, env_file, cache=DiskCache(cache_dir / "llm.sqlite3"))
        references, _ = screen_references(load_references(refs, GRAPH_REFS), refs, MIN_REF_CHARS)
        result = extract(
            references,
            client,
            chunk_chars=chunk_chars,
            limit=limit,
            detailed=detailed,
            on_progress=lambda msg: typer.echo(msg, err=True),
        )
        write_triples(result.triples, out)
    except (LLMError, OSError, ValueError, sqlite3.Error) as exc:
        typer.echo(f"Extraction stopped, nothing written (run again to continue): {exc}", err=True)
        raise typer.Exit(code=2) from exc
    usage = client.usage
    typer.echo(
        f"Wrote {out}: {len(result.triples)} triples from {result.pieces} pieces, "
        f"{result.dropped} dropped (malformed, vague name, quote not in the source); "
        f"{usage.calls} requests, {usage.cache_hits} from cache, {usage.llm_seconds:.0f}s"
    )
    for error in result.errors:
        typer.echo(f"FAILED {error}", err=True)
    if result.errors:
        raise typer.Exit(code=1)


@app.command()
def probe(
    body: Annotated[Path, typer.Option(help="Body file")],
    refs: Annotated[Path, typer.Option(help="Reference folder")],
    golden_json: Annotated[Path, typer.Option("--golden", help="golden.json of this article")],
    env_file: Annotated[Path, typer.Option(help=".env with EMBED_* / RERANK_* settings")] = Path(
        ".env"
    ),
    passage_chars: Annotated[str, typer.Option(help="Comma-separated values to try")] = "1000",
    top_refs: Annotated[str, typer.Option(help="Comma-separated; 'all' = no pruning")] = "all",
    recall_k: Annotated[str, typer.Option(help="Comma-separated")] = "20",
    top_k: Annotated[str, typer.Option(help="Comma-separated")] = "3",
    pad: Annotated[str, typer.Option(help="Comma-separated")] = "100",
    min_score: Annotated[str, typer.Option(help="Comma-separated; 'none' = never skip")] = "none",
    rerank: Annotated[bool, typer.Option(help="Use RERANK_MODEL if set")] = True,
    graph: Annotated[bool, typer.Option(help="Let the knowledge graph vote, as in mark")] = False,
    triples: Annotated[
        Path | None,
        typer.Option(
            help="triples.jsonl written by 'triples', used as in mark; needs the LLM to split the "
            "sentences"
        ),
    ] = None,
    graphify: Annotated[
        Path | None, typer.Option(help="graph.json built by graphify, used as in mark")
    ] = None,
    graph_weight: Annotated[float, typer.Option(min=0, help="As in mark")] = 1.0,
    graphify_weight: Annotated[float, typer.Option(min=0, help="As in mark")] = GRAPHIFY_WEIGHT,
    cache_dir: Annotated[Path, typer.Option(help="Embedding / rerank cache")] = DEFAULT_CACHE_DIR,
) -> None:
    """Stages A-C without the LLM: for each retrieval setting, the share of golden
    citations the judge would see, and how many pairs and characters it would read."""
    try:
        facts = read_triples(triples) if triples else []
        client = (
            OpenAICompatClient(env_file=env_file, cache=DiskCache(cache_dir / "llm.sqlite3"))
            if facts
            else NoLLM()
        )
        vector_cache = DiskCache(cache_dir / "embed.sqlite3")
        embedder = OpenAICompatEmbedder(env_file=env_file, cache=vector_cache)
        reranker = make_reranker(env_file=env_file, cache=vector_cache) if rerank else None
        references, _ = screen_references(load_references(refs), refs, MIN_REF_CHARS)
        golden = read_golden(golden_json, refs)
    except (LLMError, OSError, ValueError, KeyError, sqlite3.Error) as exc:
        typer.echo(f"Cannot set up the probe: {exc!r}", err=True)
        raise typer.Exit(code=2) from exc
    text = load_body(body)
    title = article_title(text)
    sentences = [s for b in parse_body(text) for s in b.sentences]
    typer.echo(
        f"{len(sentences)} sentences x {len(references)} references; embed {embedder.model}, "
        f"rerank {reranker.model if reranker else 'none'}"
    )
    typer.echo(
        "passage_chars top_refs recall_k top_k pad min_score | kept shown/gold pairs chars skipped"
    )
    grid = itertools.product(
        _ints(passage_chars),
        _ints(top_refs),
        _ints(recall_k),
        _ints(top_k),
        _ints(pad),
        _floats(min_score),
    )
    scored = None
    for chars, n_refs, k_recall, k_top, padding, threshold in grid:
        if chars is None or k_recall is None or k_top is None or padding is None:
            raise typer.BadParameter("only top_refs and min_score accept all / none")
        try:
            verifier = RetrievalVerifier(
                client,
                embedder,
                reranker,
                passage_chars=chars,
                passage_overlap=min(250, chars // 4),
                recall_k=k_recall,
                top_k=min(k_top, k_recall),
                pad=padding,
                min_score=threshold,
                top_refs=n_refs,
                graph=graph,
                triples=facts,
                title=title,
                graphify=graphify,
                graph_weight=graph_weight,
                graphify_weight=graphify_weight,
                index_dir=cache_dir / "index",
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        try:
            plans, errors = verifier.plan(sentences, references)
        except (LLMError, OSError, ValueError) as exc:  # a graph or triples of other references
            typer.echo(f"Probe failed: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        result = score_plan(plans, sentences, golden)
        typer.echo(
            f"{chars:>13} {n_refs or 'all':>8} {k_recall:>8} {k_top:>5} {padding:>3} "
            f"{'none' if threshold is None else threshold:>9} | {_pct(result.kept_rate):>4} "
            f"{result.shown:>3}/{result.gold_passages:<3} ({_pct(result.recall)}) "
            f"{result.pairs:>5} {result.chars:>8} {result.skipped:>7}"
            + (f"  [{len(errors)} errors]" if errors else "")
        )
        if threshold is None and result.positive_scores:
            scored = result
    if scored is not None:
        pos, neg = sorted(scored.positive_scores), sorted(scored.negative_scores)
        floor = pos[0]
        typer.echo(
            f"Stage C (rerank, last setting without min_score): cited pairs {len(pos)}, "
            f"min={pos[0]:.3f} p10={pos[len(pos) // 10]:.3f}; uncited pairs {len(neg)}, "
            f"below the cited minimum: {sum(x < floor for x in neg)} "
            f"(= pairs min_score={floor:.3f} would skip without losing a cited one)"
        )
    typer.echo(f"Cache: embed requests={embedder.requests} hits={embedder.cache_hits}")


if __name__ == "__main__":
    app()
