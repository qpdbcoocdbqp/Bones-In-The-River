"""Train a two-tower model on the cached vectors: a query tower and a cite (passage) tower, each
a residual MLP of 2 blocks, trained with a cosine-distance loss.

A block is x + W2 GELU(W1 LN(x)) on the 1024-d vector. W2 starts at zero, so an untrained tower is
the identity and the model starts at the plain cosine order.

Data: the claim and passage vectors in out/.cache (the same ones `mark --retrieve` uses; nothing
is re-embedded when the cache is warm). A passage is positive for a sentence if it covers at least
half of one of its golden quote spans.

Loss: cosine distance d = 1 - cos, as a triplet within each query (default) or pointwise (see
`cosine_distance_loss`). Negatives are the sentence's hardest original-cosine non-positives plus
random passages of the article.

Evaluation, leave-one-article-out:
- rerank:   rescore the original top `recall_k` candidates (same as RetrievalVerifier would see)
- retrieve: search the whole index with both towers (can a missed quote come back into reach?)

    PYTHONUTF8=1 PYTHONPATH=src python scripts/train_rerank.py
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from factcheck.module.app.text import parse_body
from factcheck.module.cite.index import load_or_build
from factcheck.module.cite.probe import NoLLM
from factcheck.module.cite.retrieval import RetrievalVerifier
from factcheck.module.refer.io import (
    MIN_REF_CHARS,
    load_body,
    load_references,
    read_golden,
    screen_references,
)
from factcheck.module.utils.cache import DEFAULT_CACHE_DIR, DiskCache
from factcheck.module.utils.embed import OpenAICompatEmbedder


@dataclass
class Query:
    sid: str
    q: np.ndarray  # (D,) claim vector
    gold_of: list[set[int]]  # per located golden quote: indices of the passages covering it
    hard: np.ndarray  # original-cosine top `recall_k` passage indices, best first

    @property
    def positives(self) -> set[int]:
        return set().union(*self.gold_of)


@dataclass
class Article:
    name: str
    passages: np.ndarray  # (N, D) every passage of every reference
    queries: list[Query]

    def __post_init__(self) -> None:
        # The raw cosines all sit in 0.70-0.82 (an anisotropic space), so a cosine-distance loss
        # would mostly push the whole space apart. Subtracting the article's mean passage (no
        # labels needed, so it works on an unseen article) spreads them out with nearly the same
        # order; the towers read these centered vectors.
        mean = self.passages.mean(0)
        self.tower_passages = _unit(self.passages - mean)
        self.tower_queries = _unit(np.stack([q.q for q in self.queries]) - mean)


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def build_article(
    folder: Path, embedder: OpenAICompatEmbedder, args: argparse.Namespace
) -> Article:
    refs_dir = folder / "refs"
    references, _ = screen_references(load_references(refs_dir), refs_dir, MIN_REF_CHARS)
    golden = read_golden(folder / "golden.json", refs_dir)
    sentences = [s for b in parse_body(load_body(folder / "body.md")) for s in b.sentences]
    index_dir = args.cache_dir / "index"
    index, loaded = load_or_build(
        references, embedder, args.passage_chars, args.passage_overlap, index_dir
    )
    verifier = RetrievalVerifier(NoLLM(), embedder, index_dir=index_dir)
    claims = verifier._claim_matrix(sentences)  # same cached claim vectors as `mark`
    scores = claims @ index.vectors.T
    ref_pos = {r: i for i, r in enumerate(index.ref_ids)}

    queries: list[Query] = []
    for row, sentence in enumerate(sentences):
        gold = golden.get(sentence.id)
        quotes = [
            (ref_pos[c.ref], c.span)
            for c in (gold.citations if gold else [])
            if c.span is not None and c.ref in ref_pos
        ]
        if not quotes:
            continue
        gold_of = []
        for ref, (qa, qb) in quotes:
            overlap = np.minimum(index.spans[:, 1], qb) - np.maximum(index.spans[:, 0], qa)
            covers = (index.ref_index == ref) & (overlap >= 0.5 * max(1, qb - qa))
            gold_of.append({int(i) for i in np.flatnonzero(covers)})
        hard = np.argsort(-scores[row])[: args.recall_k]
        queries.append(Query(sentence.id, claims[row], gold_of, hard))
    print(
        f"{folder.name}: {len(sentences)} sentences, {len(index)} passages (cached={loaded}), "
        f"{len(queries)} cited sentences, {sum(len(q.gold_of) for q in queries)} located quotes"
    )
    return Article(folder.name, index.vectors, queries)


class Block(nn.Module):
    """x + W2 GELU(W1 LN(x)); W2 starts at zero, so the block starts as the identity."""

    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.down(self.drop(F.gelu(self.up(self.norm(x))))))


class Tower(nn.Module):
    """vector -> 2 residual MLP blocks -> unit vector."""

    def __init__(self, dim: int, hidden: int, dropout: float, blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*(Block(dim, hidden, dropout) for _ in range(blocks)))

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.blocks(v), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, dim: int, args: argparse.Namespace) -> None:
        super().__init__()
        self.query = Tower(dim, args.hidden, args.dropout)
        self.cite = Tower(dim, args.hidden, args.dropout)


def cosine_distance_loss(
    cos: torch.Tensor, y: torch.Tensor, qid: torch.Tensor, margin: float, kind: str
) -> torch.Tensor:
    """Cosine distance d = 1 - cos.

    pointwise: d(q, p+) for positives, max(0, margin - d(q, p-)) for negatives. Fits absolute
        values, so it can lower every distance at once (collapse) or make hub passages that are
        near every query; it does not ask a positive to beat its own query's negatives.
    triplet: max(0, d(q, p+) - d(q, p-) + margin) over every (positive, negative) pair of the
        SAME query, i.e. only the order within a query's list counts.
    """
    d = 1 - cos
    pos, neg = y == 1, y == 0
    if kind == "pointwise":
        loss_pos = d[pos].mean() if pos.any() else d.new_zeros(())
        loss_neg = F.relu(margin - d[neg]).mean() if neg.any() else d.new_zeros(())
        return loss_pos + loss_neg
    same = qid[:, None] == qid[None, :]
    mask = same & pos[:, None] & neg[None, :]  # rows: positives, columns: their negatives
    if not mask.any():
        return d.new_zeros(())
    return F.relu(d[:, None] - d[None, :] + margin)[mask].mean()


def _groups(
    articles: list[Article], rng: random.Random, args: argparse.Namespace
) -> list[list[tuple[np.ndarray, np.ndarray, float]]]:
    """Per query, (query vector, passage vector, 1/0) for one epoch: all positives, `hard_neg`
    negatives from the original top candidates and `rand_neg` random passages of the article."""
    groups = []
    for art in articles:
        n = len(art.passages)
        for row, q in enumerate(art.queries):
            pos = q.positives
            if not pos:
                continue
            hard = [int(i) for i in q.hard if int(i) not in pos]
            negs = rng.sample(hard, min(args.hard_neg, len(hard)))
            negs += [i for i in rng.sample(range(n), min(args.rand_neg, n)) if i not in pos]
            qv, pv = art.tower_queries[row], art.tower_passages
            groups.append([(qv, pv[i], 1.0) for i in pos] + [(qv, pv[i], 0.0) for i in negs])
    return groups


def train(articles: list[Article], args: argparse.Namespace, seed: int, device: str) -> TwoTower:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TwoTower(articles[0].passages.shape[1], args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for _ in range(args.epochs):
        model.train()
        groups = _groups(articles, rng, args)
        rng.shuffle(groups)
        for start in range(0, len(groups), args.batch):
            chunk = [
                (g, *pair)
                for g, group in enumerate(groups[start : start + args.batch])
                for pair in group
            ]
            qid = torch.tensor([c[0] for c in chunk], device=device)
            qv = torch.from_numpy(np.stack([c[1] for c in chunk])).to(device)
            pv = torch.from_numpy(np.stack([c[2] for c in chunk])).to(device)
            y = torch.tensor([c[3] for c in chunk], device=device)
            cos = (model.query(qv) * model.cite(pv)).sum(-1)
            loss = cosine_distance_loss(cos, y, qid, args.margin, args.loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def similarity(model: TwoTower | None, art: Article, device: str) -> np.ndarray:
    """(queries, passages) cosine after the towers (or the raw cosine without a model)."""
    if model is None:
        return np.stack([x.q for x in art.queries]) @ art.passages.T
    model.eval()
    qt = model.query(torch.from_numpy(art.tower_queries).to(device))
    pt = model.cite(torch.from_numpy(art.tower_passages).to(device))
    return (qt @ pt.T).cpu().numpy()


def metrics(art: Article, sim: np.ndarray, ks: list[int], rerank: bool) -> tuple[int, ...]:
    """(quotes, hits@k for each k, sum of reciprocal ranks over sentences). rerank: rank only the
    original top candidates; otherwise the whole index."""
    hits = [0] * len(ks)
    rr = 0.0
    for row, q in enumerate(art.queries):
        order = q.hard[np.argsort(-sim[row, q.hard])] if rerank else np.argsort(-sim[row])
        rank = {int(p): r for r, p in enumerate(order)}
        for cover in q.gold_of:
            best = min((rank[p] for p in cover if p in rank), default=None)
            for j, k in enumerate(ks):
                hits[j] += best is not None and best < k
        first = min((rank[p] for p in q.positives if p in rank), default=None)
        rr += 0.0 if first is None else 1.0 / (first + 1)
    return (sum(len(q.gold_of) for q in art.queries), *hits, rr)


def _row(name: str, base: tuple, learned: tuple, ks: list[int], n_queries: int) -> str:
    cells = [
        f"R@{k} {base[j + 1] / base[0]:.2f}->{learned[j + 1] / learned[0]:.2f}"
        for j, k in enumerate(ks)
    ]
    cells.append(f"MRR {base[-1] / n_queries:.2f}->{learned[-1] / n_queries:.2f}")
    return f"  {name:<10} " + "  ".join(cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--examples", type=Path, default=Path("examples"))
    parser.add_argument("--articles", default="coreweave,figma,shopify")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--passage-chars", type=int, default=800)
    parser.add_argument("--passage-overlap", type=int, default=200)
    parser.add_argument("--recall-k", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=1024, help="MLP hidden width")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--loss", choices=["triplet", "pointwise"], default="triplet")
    parser.add_argument("--margin", type=float, default=0.1, help="in cosine distance")
    parser.add_argument("--hard-neg", type=int, default=16)
    parser.add_argument("--rand-neg", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16, help="queries per step")
    parser.add_argument("--seeds", type=int, default=3, help="models averaged per fold")
    parser.add_argument("--save", type=Path, default=Path("out/rerank/two_tower.pt"))
    parser.add_argument("--test", default="", help="held-out articles; disables leave-one-out")
    parser.add_argument("--ks", default="1,3,5,10,16,60", help="R@k cut-offs to report")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = OpenAICompatEmbedder(cache=DiskCache(args.cache_dir / "embed.sqlite3"))
    articles = [build_article(args.examples / a, embedder, args) for a in args.articles.split(",")]
    held_out = [build_article(args.examples / a, embedder, args) for a in args.test.split(",") if a]
    # --test: train once on all --articles, evaluate on the held-out ones (nothing tuned on them);
    # otherwise leave-one-article-out over --articles
    folds = (
        [(articles, t) for t in held_out]
        if held_out
        else [([a for a in articles if a is not t], t) for t in articles]
    )
    scheme = "held-out" if held_out else "leave-one-article-out"

    ks = [int(k) for k in args.ks.split(",")]
    totals = {mode: [np.zeros(len(ks) + 2), np.zeros(len(ks) + 2)] for mode in ("rerank", "full")}
    lines = {mode: [] for mode in totals}
    n_all = 0
    for train_set, test in folds:
        sim = (
            sum(
                similarity(train(train_set, args, seed, device), test, device)
                for seed in range(args.seeds)
            )
            / args.seeds
        )
        base = similarity(None, test, device)
        n_all += len(test.queries)
        for mode in totals:
            b = metrics(test, base, ks, mode == "rerank")
            m = metrics(test, sim, ks, mode == "rerank")
            totals[mode][0] += b
            totals[mode][1] += m
            lines[mode].append(_row(test.name, b, m, ks, len(test.queries)))

    for mode, title in (("rerank", f"original top {args.recall_k}"), ("full", "whole index")):
        print(f"\n{mode}: {title}, {scheme} (cosine -> two-tower)")
        print("\n".join(lines[mode]))
        print(_row("pooled", tuple(totals[mode][0]), tuple(totals[mode][1]), ks, n_all))

    final = train(articles, args, 0, device)
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": final.state_dict(), "args": vars(args)}, args.save)
    print(f"\nmodel trained on all articles saved to {args.save}")


if __name__ == "__main__":
    main()
