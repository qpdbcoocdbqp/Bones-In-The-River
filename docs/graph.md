# Knowledge graph retrieval: experiment results (2026-12-30)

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

### HiRAG v1, direct hits, on whole articles (1 quote)

| Article | Recall, rerank | Recall, HiRAG | Change | Precision, rerank | Precision, HiRAG | Change |
|---|---|---|---|---|---|---|
| coreweave | .281 (25/89) | .292 (26/89) | +.011 [−.026, +.048] | .556 (25/45) | .619 (26/42) | +.063 [−.058, +.177] |
| figma | .361 (26/72) | .375 (27/72) | +.014 [−.046, +.075] | .333 (26/78) | .370 (27/73) | +.037 [−.018, +.102] |
| taketwo | .442 (23/52) | .481 (25/52) | +.038 [+.000, +.105] | .590 (23/39) | .581 (25/43) | −.008 [−.056, +.043] |
| **All three** | .347 (74/213) | .366 (78/213) | +.019 [−.010, +.048] | .457 (74/162) | .494 (78/158) | +.037 [−.006, +.081] |

suno has no golden quotes; shopify has no `R*.md` references. HiRAG v1 was chosen on coreweave.

### Up to 3 quotes per (sentence, reference) (`--max-quotes 3`), change from the baseline above

| Method | Recall | Change | Precision | Change |
|---|---|---|---|---|
| rerank | .303 (27/89) | +.022 [−.023, +.065] | .458 (27/59) | −.098 [−.204, −.012] |
| + B | .281 (25/89) | +.000 [−.057, +.051] | .417 (25/60) | −.139 [−.274, −.020] |
| + HiRAG v1 | .292 (26/89) | +.011 [−.040, +.057] | .464 (26/56) | −.091 [−.220, +.022] |
| + LeanRAG v1 | .270 (24/89) | −.011 [−.072, +.044] | .414 (24/58) | −.142 [−.282, −.019] |

### Claim → evidence (each sentence split into 1–4 claims, each judged on its own; rerank retrieval)

Same excerpts, judge, prompts and recheck as the baseline. Overlapping quotes count once. "All quotes" was set as the primary variant before the run.

| Article | Sentences | Claims | Sentences with 1 / 2 / 3 / 4 claims |
|---|---|---|---|
| coreweave | 58 | 107 | 21 / 28 / 6 / 3 |
| figma | 46 | 84 | 20 / 18 / 4 / 4 |

| Variant | Article | Recall | Change | Precision | Change |
|---|---|---|---|---|---|
| rerank (baseline) | coreweave | .281 (25/89) | | .556 (25/45) | |
| | figma | .361 (26/72) | | .333 (26/78) | |
| | **Both** | .317 (51/161) | | .415 (51/123) | |
| All quotes (primary) | coreweave | .337 (30/89) | +.056 [+.000, +.119] | .341 (30/88) | −.215 [−.328, −.116] |
| | figma | .389 (28/72) | +.028 [−.040, +.095] | .230 (28/122) | −.104 [−.178, −.038] |
| | **Both** | .360 (58/161) | +.043 [−.000, +.090] | .276 (58/210) | −.138 [−.198, −.078] |
| Quotes that fully support a claim | coreweave | .202 (18/89) | −.079 [−.171, +.013] | .419 (18/43) | −.137 [−.306, +.019] |
| | figma | .236 (17/72) | −.125 [−.238, −.038] | .250 (17/68) | −.083 [−.169, +.004] |
| | **Both** | .217 (35/161) | −.099 [−.166, −.032] | .315 (35/111) | −.099 [−.180, −.013] |
| One quote per claim | coreweave | .247 (22/89) | −.034 [−.102, +.038] | .373 (22/59) | −.183 [−.294, −.062] |
| | figma | .181 (13/72) | −.181 [−.288, −.083] | .241 (13/54) | −.093 [−.204, +.007] |
| | **Both** | .217 (35/161) | −.099 [−.159, −.037] | .310 (35/113) | −.105 [−.183, −.020] |
| Baseline + quotes that fully support a claim | coreweave | .360 (32/89) | +.079 [+.033, +.132] | .457 (32/70) | −.098 [−.206, −.003] |
| | figma | .375 (27/72) | +.014 [+.000, +.042] | .260 (27/104) | −.074 [−.111, −.037] |
| | **Both** | .366 (59/161) | +.050 [+.020, +.081] | .339 (59/174) | −.076 [−.123, −.035] |

| Both articles, golden quotes found / quotes cited | Sentences | Golden quotes | Baseline | All quotes | Baseline + full |
|---|---|---|---|---|---|
| 1 claim | 41 | 55 | 17 / 57 | 17 / 63 | 17 / 64 |
| 2 or more claims | 63 | 106 | 34 / 66 | 41 / 147 | 42 / 110 |

| Quotes that overlap no baseline quote (both articles) | All quotes | Baseline + full |
|---|---|---|
| Total | 109 | 51 |
| Golden for this sentence | 13 | 8 |
| Golden for another sentence | 43 | 20 |
| Another passage of a reference golden cites here | 22 | 11 |
| A reference golden does not cite here | 31 | 12 |

### Picking 1–2 quotes per sentence (coreweave + figma, 104 sentences, 161 golden quotes)

Candidates: the baseline quotes plus all claim quotes, overlapping ones merged, 232 in total. gemma sees the whole sentence and all its candidates and picks up to 2. Primary, set before the run: up to 2, order 1.

| Quotes kept | Recall | Change | Precision | Change |
|---|---|---|---|---|
| rerank (baseline) | .317 (51/161) | | .415 (51/123) | |
| All candidates | .398 (64/161) | +.081 [+.044, +.120] | .276 (64/232) | −.139 [−.189, −.091] |
| **gemma, up to 2, order 1 (primary)** | .261 (42/161) | −.056 [−.107, −.006] | .400 (42/105) | −.015 [−.079, +.053] |
| gemma, up to 2, order 2 | .280 (45/161) | −.037 [−.086, +.008] | .421 (45/107) | +.006 [−.064, +.076] |
| gemma, up to 2, order 3 | .298 (48/161) | −.019 [−.066, +.029] | .449 (48/107) | +.034 [−.036, +.105] |
| gemma, picked in 2 or more of the 3 orders | .286 (46/161) | −.031 [−.081, +.019] | .447 (46/103) | +.032 [−.045, +.107] |
| gemma, best 1, order 1 | .236 (38/161) | −.081 [−.130, −.030] | .447 (38/85) | +.032 [−.044, +.111] |
| Best 2 by rerank score | .342 (55/161) | +.025 [−.014, +.066] | .367 (55/150) | −.048 [−.109, +.009] |
| Best 1 by rerank score | .230 (37/161) | −.087 [−.148, −.026] | .435 (37/85) | +.021 [−.069, +.110] |
| Random 2 | .292 (47/161) | −.025 [−.068, +.018] | .313 (47/150) | −.101 [−.166, −.045] |
| Baseline quotes only, gemma, up to 2 | .242 (39/161) | −.075 [−.115, −.038] | .476 (39/82) | +.061 [+.004, +.124] |
| Perfect pick, up to 2 (uses the golden quotes) | .398 (64/161) | +.081 [+.044, +.120] | 1.000 (64/64) | +.585 [+.504, +.658] |

| Primary, by article | Recall | Change | Precision | Change |
|---|---|---|---|---|
| coreweave | .303 (27/89) | +.022 [−.036, +.090] | .491 (27/55) | −.065 [−.175, +.057] |
| figma | .208 (15/72) | −.153 [−.228, −.075] | .300 (15/50) | −.033 [−.110, +.041] |

| Candidates per sentence | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Sentences | 19 | 20 | 19 | 29 | 6 | 6 | 2 | 3 |

Same first pick in all 3 orders: 41 of the 65 sentences with 2 or more candidates.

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

### Ceiling of any better retrieval (uses the golden quotes; analysis only)

Added: the golden passage is always among the excerpts. Only: nothing but the golden passages is shown for a cited reference. Same judge.

| Article | Recall, rerank | Added | Only | Precision, rerank | Added | Only |
|---|---|---|---|---|---|---|
| coreweave | .281 (25/89) | .360 (32/89) | .360 (32/89) | .556 (25/45) | .615 (32/52) | .667 (32/48) |
| figma | .361 (26/72) | .375 (27/72) | .472 (34/72) | .333 (26/78) | .338 (27/80) | .459 (34/74) |
| taketwo | .442 (23/52) | .519 (27/52) | .500 (26/52) | .590 (23/39) | .628 (27/43) | .684 (26/38) |
| **All three** | .347 (74/213) | .404 (86/213) | .432 (92/213) | .457 (74/162) | .491 (86/175) | .575 (92/160) |

### Structure of the golden quotes

| | coreweave | figma |
|---|---|---|
| Golden quotes | 89 | 72 |
| Most that 1 quote per (sentence, reference) can find | 67 (75%) | 60 (83%) |
| Wrong passages | 22 | 20 |
| ... another golden quote of the same (sentence, reference) was found | 11 | 3 |
| ... the cited quote is golden for another sentence | 12 | 8 |
| A sentence next to it cites within 800 characters | 32% | 30% |
| Same for a random place | 5% | 7% |

| Votes next to rerank, top 5 hits (coreweave + figma, of 158) | Hits | vs rerank |
|---|---|---|
| rerank | 115 | |
| + the sentences 1 before and after | 110 | −5 [−15, 5] |
| + the other sentences of the paragraph | 116 | +1 [−7, 9] |
| + neighbouring passages | 113 | −2 [−8, 4] |
| + passages often ranked high | 105 | −10 [−19, −1] |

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

### Concept keywords (coreweave, 749 concepts, 87 locatable golden quotes)

v1: concepts the LLM named freely per passage, synonyms merged; article sentences pick from that list. v2: passages also pick from the list. Soft: similar concepts count in part.

| | v1 | v2 |
|---|---|---|
| Tags per passage | 3.0 | 7.4 |
| Concepts in one passage only | 590 | 236 |
| Quotes sharing a concept with their sentence | 39 (45%) | 59 (68%) |
| Golden passages sharing a concept | 33% | 54% |
| Other passages of the same reference sharing one | 3% | 8% |

| Ranking (out of 89) | Top 3 | Top 5 | Top 8 | Top 16 | Top 5 vs rerank |
|---|---|---|---|---|---|
| rerank | 50 | 59 | 70 | 78 | |
| rerank + v1 | 53 | 59 | 70 | 79 | +0 [−4, 4] |
| rerank + v1, soft | 51 | 55 | 66 | 80 | −4 [−12, 4] |
| rerank + v2 | 55 | 63 | 70 | 81 | +4 [0, 9] |
| rerank + v2, soft | 55 | 63 | 69 | 80 | +4 [−2, 11] |

### Terms cut from the text by TF-IDF / NER, then filtered by the LLM (coreweave)

TF-IDF: noun phrases of 1-4 words, top 12 per passage. NER: GLiNER medium v2.1, 13 business labels. Text: a passage has the terms that occur in it. LLM: plus those the LLM picks for it. Sentences pick from the list in every row. Retrieval only: final recall / precision not tested.

| Terms | Candidates | Kept by the LLM | Vocabulary | In 1 passage only | In 2 or more references | Passages covered (of 338) |
|---|---|---|---|---|---|---|
| TF-IDF | 1,736 | 1,158 (67%) | 952 | 220 (23%) | 235 (25%) | 338 |
| NER | 591 | 530 (90%) | 451 | 181 (40%) | 96 (21%) | 296 |
| Both | 2,013 | 1,404 (70%) | 1,120 | 336 (30%) | 246 (22%) | 338 |

Filtering all 2,013 candidates took the LLM 282 s.

| Terms | Picked per sentence (92) | Picked per passage (338) | LLM seconds for picking |
|---|---|---|---|
| TF-IDF | 4.6 | 6.8 | 189 |
| NER | 4.1 | 5.8 | 190 |
| Both | 4.4 | 6.7 | 180 |

| Ranking (out of 89) | Top 3 | Top 5 | Top 8 | Top 16 | Top 5 vs rerank | Quotes linked (of 87) | Golden passages linked | Other passages linked | Golden above others, terms alone |
|---|---|---|---|---|---|---|---|---|---|
| rerank | 50 | 59 | 70 | 78 | | | | | |
| + LLM-named concepts, v2 | 55 | 63 | 70 | 81 | +4 [0, 9] | 59 | 54% | 8% | 81% |
| + TF-IDF, text | 44 | 55 | 72 | 79 | −4 [−8, −1] | 49 | 49% | 16% | 71% |
| + TF-IDF, LLM | 47 | 58 | 72 | 81 | −1 [−7, 6] | 68 | 68% | 26% | 80% |
| + NER, text | 48 | 58 | 72 | 81 | −1 [−6, 5] | 48 | 49% | 15% | 71% |
| + NER, LLM | 49 | 56 | 70 | 80 | −3 [−9, 3] | 64 | 63% | 23% | 79% |
| + both, text | 43 | 59 | 70 | 80 | +0 [−4, 5] | 43 | 44% | 13% | 70% |
| + both, LLM | 48 | 57 | 70 | 80 | −2 [−8, 3] | 60 | 60% | 22% | 78% |

Golden above others: share of the other passages of the same reference that the golden passage outscores using the terms alone (ties count half; 50% is chance).

## 4. Graph size

| Article | Passages | Terms | Edges |
|---|---|---|---|
| coreweave | 338 | 10,747 | 32,768 |
| figma | 200 | 5,631 | 15,560 |
| suno | 304 | 7,563 | 22,635 |
| taketwo | 420 | 10,535 | 33,056 |

| HiRAG v1 | Triples | Nodes per level |
|---|---|---|
| figma | 409 | 545 → 71 → 8 → 8 |
| taketwo | 880 | 1,046 → 144 → 12 |
| suno | 597 | 753 → 72 → 14 |

| coreweave, 646 triples | Nodes per level |
|---|---|
| HiRAG v1 | 828 → 37 |
| HiRAG v2 | 751 → 97 → 16 → 5 |
| LeanRAG v1 | 828 → 41 → 1 |
| LeanRAG v2 | 751 → 65 → 5 → 1 |
| Chunk summary tree | 338 → 42 → 5 |
| Triple summary tree | 646 → 64 → 6 |

HiRAG and LeanRAG are simplified reimplementations, not the official code. The median entity description is 8 English words in v1 and 19 in v2.
