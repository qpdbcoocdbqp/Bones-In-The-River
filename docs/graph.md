# Knowledge graph retrieval: experiment results (2026-12-29)

- Baseline (original method): rerank. 120 candidate passages, top 5 per reference, `pad` 200, 1 quote per (sentence, reference).
- Models: gemma-4-E4B (Q4) for judging and extraction, `bge` for embeddings. Only `R*.md` references are used.
- B: article sentences are split into English facts, which are matched to the references' triples by embedding. In section 1, every "+" is fused with rerank by RRF.
- Brackets hold the 95% bootstrap CI of the change from the baseline, not corrected for multiple comparisons. Each setting was run once.

## 1. Final recall / precision (coreweave, 58 sentences, 89 golden quotes)

| Method | Retrieval hits, top 5 | Recall | Change | Precision | Change |
|---|---|---|---|---|---|
| **rerank (baseline)** | 59 | .281 (25/89) | | .556 (25/45) | |
| + graph | 58 | .247 (22/89) | −.034 [−.100, +.028] | .449 (22/49) | −.107 [−.202, +.003] |
| + B | 65 | .281 (25/89) | +.000 [−.045, +.043] | .556 (25/45) | +.000 [−.125, +.113] |
| + graph + B | 61 | .258 (23/89) | −.022 [−.065, +.018] | .500 (23/46) | −.056 [−.148, +.029] |
| + HiRAG v1, direct hits | 63 | .292 (26/89) | +.011 [−.026, +.048] | .619 (26/42) | +.063 [−.058, +.177] |
| + LeanRAG v1, as in the paper | 60 | .258 (23/89) | −.022 [−.067, +.021] | .575 (23/40) | +.019 [−.071, +.098] |
| + flat entities, v2 | 63 | .247 (22/89) | −.034 [−.074, +.000] | .478 (22/46) | −.077 [−.145, −.012] |
| + HiRAG v2, direct hits | 62 | .258 (23/89) | −.022 [−.069, +.021] | .489 (23/47) | −.066 [−.138, −.006] |
| + LeanRAG v2, as in the paper | 57 | .225 (20/89) | −.056 [−.105, −.013] | .455 (20/44) | −.101 [−.170, −.044] |
| + chunk summary tree | 58 | .281 (25/89) | +.000 [−.055, +.054] | .510 (25/49) | −.045 [−.135, +.046] |
| + triple summary tree | 60 | .247 (22/89) | −.034 [−.074, +.000] | .489 (22/45) | −.067 [−.152, +.008] |

v2 is queried with the Chinese sentence, the others with English facts (except the graph).

### Up to 3 quotes per (sentence, reference) (`--max-quotes 3`), change from the baseline above

| Method | Recall | Change | Precision | Change |
|---|---|---|---|---|
| rerank | .303 (27/89) | +.022 [−.023, +.065] | .458 (27/59) | −.098 [−.204, −.012] |
| + B | .281 (25/89) | +.000 [−.057, +.051] | .417 (25/60) | −.139 [−.274, −.020] |
| + HiRAG v1 | .292 (26/89) | +.011 [−.040, +.057] | .464 (26/56) | −.091 [−.220, +.022] |
| + LeanRAG v1 | .270 (24/89) | −.011 [−.072, +.044] | .414 (24/58) | −.142 [−.282, −.019] |

### Judge model: gemma vs Opus (rerank retrieval, 20 random sentences, 29 golden quotes, 20 of them shown to the model)

| Judge | Recall | Precision | Wrong passage | Missed retrieval | Missed judgement | Over-strict | Shared quote | Unlocated |
|---|---|---|---|---|---|---|---|---|
| gemma | .276 (8/29) | .500 (8/16) | 8 | 4 | 5 | 2 | 1 | 1 |
| Opus | .448 (13/29) | .310 (13/42) | 13 | 0 | 0 | 0 | 2 | 1 |
| Difference | +.172 [+.065, +.286] | −.190 [−.359, −.026] | | | | | | |

Opus judged all 80 (sentence, reference) pairs in one context; gemma judged each pair separately.

### The 64 golden quotes the baseline misses

| Wrong passage | Missed retrieval | Missed judgement | Over-strict | Unlocated | Shared quote |
|---|---|---|---|---|---|
| 22 | 19 | 13 | 7 | 2 | 1 |

## 2. Retrieval (coreweave, golden quotes out of 89 that are fully inside the text shown to the LLM)

The 120 candidate passages cover 83 of the quotes.

| Ranking | Top 3 | Top 5 | Top 8 | Top 16 |
|---|---|---|---|---|
| cosine | 42 | 53 | 58 | 73 |
| **rerank (baseline)** | 50 | 59 | 70 | 78 |
| rerank + cosine | 49 | 58 | 64 | 78 |
| rerank + graph | 49 | 58 | 69 | 79 |
| rerank + A (whole Chinese sentence matched to triples) | 48 | 62 | 70 | 81 |
| rerank + B | 56 | 65 | 72 | 81 |
| rerank + graph + A | 47 | 60 | 71 | 81 |
| rerank + graph + B | 50 | 61 | 72 | 83 |
| cosine + graph + B | 43 | 58 | 62 | 77 |
| rerank + flat entities | 51 | 63 | 71 | 81 |
| rerank + HiRAG, direct hits | 51 | 63 | 71 | 81 |
| rerank + HiRAG, with paths | 39 | 54 | 61 | 80 |
| rerank + LeanRAG, official settings | 34 | 43 | 60 | 76 |
| rerank + LeanRAG, as in the paper | 48 | 60 | 68 | 78 |
| rerank + B + flat entities | 48 | 67 | 73 | 81 |
| rerank + B + HiRAG, direct hits | 48 | 67 | 73 | 81 |
| rerank + chunks, leaves only | 51 | 61 | 68 | 78 |
| rerank + chunks, leaves and summaries | 49 | 58 | 66 | 80 |
| rerank + chunks, summaries only | 47 | 56 | 68 | 79 |
| rerank + triples, leaves only | 53 | 63 | 71 | 82 |
| rerank + triples, leaves and summaries | 50 | 60 | 70 | 78 |
| rerank + triples, summaries only | 44 | 53 | 69 | 80 |

rerank + B vs rerank: top 3 +6 [0, 14], top 5 +6 [1, 12], top 8 +2 [−2, 6], top 16 +3 [0, 8]. HiRAG and LeanRAG are v1 here.

### Top 5 hits of both HiRAG and LeanRAG versions (all fused with rerank by RRF)

| | English facts, v1 | English facts, v2 | Chinese sentence, v1 | Chinese sentence, v2 |
|---|---|---|---|---|
| Flat entities | 63 | 57 | 57 | 63 |
| HiRAG, direct hits | 63 | 57 | 57 | 62 |
| HiRAG, with paths | 54 | 59 | 50 | 62 |
| LeanRAG, official settings | 43 | 49 | 39 | 46 |
| LeanRAG, as in the paper | 60 | 54 | 55 | 57 |

### Without rerank (hits, top 5 / top 16)

| Ranking | coreweave (89) | figma R2, R5 (44) |
|---|---|---|
| cosine | 53/72 | 26/37 |
| cosine + graph | 53/76 | 28/41 |
| A | 57/69 | 31/39 |
| A + graph | 56/77 | 34/40 |
| B | 57/70 | not tested |
| B + graph | 58/78 | not tested |
| English facts matched directly to passages | 52/73 | not tested |

### taketwo (`probe`, 52 quotes)

| `top_k` | rerank | rerank + graph | cosine | cosine + graph |
|---|---|---|---|---|
| 3 | 33 | 33 | 30 | 31 |
| 5 | 37 | 38 | 35 | 34 |
| 8 | 40 | 40 | 39 | 42 |
| 16 | 45 | 48 | 46 | 46 |

### Each ranking alone (coreweave, figma and taketwo, 213 quotes, top 16 per reference)

| | English terms and figures only | Plus Chinese-English concept terms |
|---|---|---|
| Graph | 110 | 167 |
| BM25 | 105 | 165 |

### 2 extra passages per reference (3 articles, 213 quotes)

| Original output | + graph | + BM25 |
|---|---|---|
| 169 | 180 | 177 |

### Dropping the 25% of quotes with the lowest graph score (157 system quotes)

| | Recall | Precision |
|---|---|---|
| Before | .347 | .471 |
| After | .300 | .485 |

AUC of the graph score for telling right quotes from wrong ones: .54 (taketwo .46).

## 3. Triple extraction (figma R2, R5, 44 golden quotes, `bge`, no rerank)

| Ranking | Top 5 | Top 8 | Top 16 | MRR | Triples | LLM seconds |
|---|---|---|---|---|---|---|
| cosine | 26 | 31 | 37 | .450 | | |
| cosine + graph | 28 | 34 | 41 | .461 | | |
| graph + original prompt (in use) | 26 | 31 | 39 | .455 | 173 | 98 |
| Graph + LightRAG | 27 | 33 | 39 | .471 | 107 | 125 |
| Graph + LangExtract | 27 | 32 | 38 | .453 | 219 | 200 |
| Graph + Graphiti | 26 | 35 | 40 | .472 | 122 | 157 |

Quotes from which a triple was extracted: original prompt 35/44, LightRAG 15/44.

## 4. Graph size

| Article | Passages | Terms | Edges |
|---|---|---|---|
| coreweave | 338 | 10,747 | 32,768 |
| figma | 200 | 5,631 | 15,560 |
| suno | 304 | 7,563 | 22,635 |
| taketwo | 420 | 10,535 | 33,056 |

| coreweave, 646 triples | Nodes per level |
|---|---|
| HiRAG v1 | 828 → 37 |
| HiRAG v2 | 751 → 97 → 16 → 5 |
| LeanRAG v1 | 828 → 41 → 1 |
| LeanRAG v2 | 751 → 65 → 5 → 1 |
| Chunk summary tree | 338 → 42 → 5 |
| Triple summary tree | 646 → 64 → 6 |

HiRAG and LeanRAG are simplified reimplementations, not the official code. The median entity description is 8 English words in v1 and 19 in v2.
