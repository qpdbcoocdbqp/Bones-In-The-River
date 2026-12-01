# 用 deep learning 模型排序內文（段落）的試驗紀錄

目標：`mark --retrieve` 先用 cosine 從所有 refs 召回每句的 top `recall_k` 段落，再取 top `top_k`（預設 16）給 LLM 判斷。這裡試的是在已快取的向量上再學一層，讓正確引文排得更前面。腳本：[scripts/train_rerank.py](../scripts/train_rerank.py)。

## 結論

- **沒有一個設定穩定贏過 cosine。** 最好的設定在 leave-one-article-out（LOAO）上 R@16 從 0.51 升到 0.59–0.60；用沒調過參數的第 4 篇（taketwo）驗證時，R@16 反而從 0.65 掉到 0.62。
- 雙塔只在前幾名有用：taketwo 上 R@5 從 0.29 升到 0.40。若 `top_k` 降到 3–5 才有實際好處，需要另外用 `probe` 看端到端。
- 瓶頸是**資料量**：只有 154 句有引文（3 篇），學習率超過 1e-6 或訓練太久就 overfit。切小段落、換架構都改變不了。
- 模型**沒有**接進 `RetrievalVerifier`。已訓練的權重在 `out/rerank/two_tower.pt`（MLP 版，用 coreweave、figma、shopify 訓練）。
- 召回比排序更限制上限：top-60 只涵蓋 80% 的 quote（190/237），其餘在排序前就已漏掉。

## 資料與評估

| 文章 | 句數 | 段落數（800/200） | 有引文句 | 可定位 quote |
|---|---|---|---|---|
| coreweave | 92 | 338 | 57 | 87 |
| figma | 78 | 200 | 46 | 71 |
| shopify | 86 | 516 | 51 | 79 |
| taketwo（只用於留出測試） | 95 | 約 400 | 39 | 52 |

- 向量取自 `out/.cache`（與 `mark --retrieve` 相同的 claim 與 passage 向量），不重新 embedding。
- 正例：覆蓋 golden quote 一半以上的段落。
- 負例：該句原本 cosine 最高的非正例（`--hard-neg` 16）加同一篇隨機段落（`--rand-neg` 8）。
- 評估：
  - **LOAO**：用兩篇訓練、測第三篇，多個 seed 平均。**超參數是看這張表挑的，沒有另外的驗證集，數字偏樂觀。**
  - **留出測試**（`--test taketwo`）：用三篇訓練，測第 4 篇，參數完全沒調過。
  - **rerank**：只重排原本 top `recall_k`；**full**：兩個塔重新搜整個索引（看能否把漏掉的 quote 拉回來）。
- 指標：R@k = 前 k 段涵蓋的 quote 比例；MRR 以句為單位。「->」左邊是 cosine，右邊是學習後。

## 最佳設定（腳本預設）

殘差 MLP 雙塔：query 塔與 cite 塔各 2 個 block，`x + W2·GELU(W1·LN(x))`，寬度 1024，每塔約 4.2M 參數；W2 初始化為 0，所以未訓練時是恆等函數，等同 cosine。輸入向量先減去該篇 passage 平均向量（不需標籤）再正規化。損失為 triplet cosine distance：`max(0, d(q,p+) - d(q,p-) + margin)`，`d = 1 - cos`，只在同一句的候選之間比較。

`lr 1e-6`、20 epochs、`margin 0.1`、dropout 0.1、weight decay 0.05、batch 16 句、5 seeds。

```bash
PYTHONUTF8=1 PYTHONPATH=src python scripts/train_rerank.py            # LOAO
PYTHONUTF8=1 PYTHONPATH=src python scripts/train_rerank.py --test taketwo
```

### LOAO（rerank top-60，三篇合併）

| | R@1 | R@3 | R@5 | R@10 | R@16 | R@60 | MRR |
|---|---|---|---|---|---|---|---|
| cosine -> 雙塔 | .14->.14 | .25->.27 | .34->.36 | .45->.48 | .51->.59 | .80->.80 | .30->.31 |

各篇 R@16：coreweave .44->.62、figma .48->.58、shopify .61->.58（唯一變差）。搜整個索引時 R@16 .51->.57。

### 留出測試 taketwo（52 個 quote，5 seeds，參數未調）

| | R@1 | R@3 | R@5 | R@10 | R@16 | R@60 | MRR |
|---|---|---|---|---|---|---|---|
| rerank | .15->.17 | .25->.31 | .29->.40 | .52->.50 | .65->.62 | .88->.88 | .29->.34 |
| full | .15->.17 | .25->.31 | .29->.40 | .52->.48 | .65->.60 | .88->.88 | .29->.34 |

每個 quote 約佔 0.019，±0.03 以內視為雜訊。`mark` 預設送 16 段，所以這裡的 R@16 是實際關鍵；它沒有進步。

## 試驗過程

依時間順序。表中皆為三篇合併 LOAO 的 rerank。

### 1. Listwise Transformer reranker

輸入 [query token + 60 個候選 token]，候選 token 為 q⊙p 向量加 7 個列表特徵（與最高分差距、同 ref 佔比、相鄰段落分數等），最後把 cosine 加回輸出作為 skip，listwise softmax loss，2 層 Transformer。

| 設定 | R@5 | R@10 | R@16 | MRR |
|---|---|---|---|---|
| cosine | .34 | .45 | .51 | .30 |
| 向量 + 列表特徵，40 epochs | .32 | .43 | .50 | .31 |
| 只用列表特徵 | .34 | .43 | .50 | .31 |
| 向量 + 列表特徵，15 epochs | .35 | .44 | .51 | .31 |

結果：全部與 cosine 持平，shopify R@10 從 .54 掉到 .47。放棄。

### 2. 雙塔，16 個 token × 64 維的 Transformer

每塔 2 層 Transformer，把 1024 維切成 16 個 token，殘差加回輸入。

- **pointwise cosine distance**（正例 `1-cos`，負例 `max(0, margin - d)`）：1 個 epoch 內整個空間塌向同一方向（所有 pair 平均 cosine 從 0 升到 0.30），之後出現與所有 query 都近的 hub 段落，連訓練集 R@10 都下降。R@10 .45->.24。
- **改 triplet**（只比同一句的候選）：

| 設定 | R@10 | R@16 | MRR | full R@60 |
|---|---|---|---|---|
| pointwise | .45->.24 | .51->.38 | .30->.14 | .80->.44 |
| triplet（margin 0.1、lr 1e-4、10 epochs） | .45->.39 | .51->.48 | .30->.20 | .80->.71 |

- 觀察：原始 cosine 全部擠在 0.70–0.82（各向異性），所以加了「減去該篇 passage 平均向量」的置中。單看置中不訓練，排序幾乎不變（R@10 .45->.43）。
- coreweave 有進步（R@16 .44->.62），shopify 明顯變差（R@10 .54->.28）。換篇文章學到的轉換就不一定適用，訓練越久越差。

### 3. 單一 token（1024 維）Transformer

序列長度為 1，attention 權重恆為 1，實質是 V/O 投影加 FFN，每塔 12.6M 參數。**學習率決定一切**：

| lr | R@10 | R@16 | MRR |
|---|---|---|---|
| 1e-4 | .45->.22 | .51->.30 | .30->.14 |
| 1e-5 | .45->.45 | .51->.57 | .30->.28 |
| 3e-6（10 epochs） | .45->.49 | .51->.60 | .30->.33 |
| **1e-6（20 epochs）** | **.45->.49** | **.51->.60** | **.30->.33** |

第一次贏過 cosine。各篇 R@16：coreweave .44->.64、figma .48->.54、shopify .61->.62（R@10 .54->.46）。只能在恆等函數附近做很小的修正。`--epochs 0` 與 cosine 結果約相同（確認初始化為恆等）。

### 4. 殘差 MLP（目前預設）

把單一 token Transformer 換成 MLP，參數剩三分之一。

| 設定 | R@10 | R@16 | MRR |
|---|---|---|---|
| lr 1e-6、20 epochs（預設、5 seeds） | .45->.48 | .51->.59 | .30->.31 |
| lr 3e-6、10 epochs | .45->.49 | .51->.59 | .30->.32 |
| lr 1e-5、10 epochs | .45->.49 | .51->.60 | .30->.31 |

與 Transformer 差距在雜訊內。MLP 在 lr 1e-5 仍穩定（Transformer 同樣 lr 時 R@16 只有 .57），所以保留 MLP。

### 5. 第 4 篇留出測試（taketwo）

見上方留出測試表：R@3、R@5 有進步，R@10、R@16 變差，**LOAO 的 R@16 進步沒有重現**。這份 golden 是 Claude 對照原文標的（不是人工標註，也沒用 embedding 檢索，故不偏向 cosine），full/partial 的界線可能與你的判斷不同；12 句 full、27 句 partial、56 句 none。`examples/` 在 `.gitignore`，golden 不進 git。

### 6. 段落切成 400 字

先用 cosine 比較「給 LLM 看的字數相同」時，quote 被完整看到（重疊 ≥ 90%）的比例：

| 段落長度 | 約 2k 字 | 4k | 8k | 12.8k |
|---|---|---|---|---|
| 200 | .21 | .27 | .38 | .45 |
| 400 | .27 | .33 | .43 | .56 |
| 800（目前） | .22 | .33 | .45 | .53 |
| 1200 | .20 | .28 | .38 | .47 |

400 略好（約 +3 至 5 個百分點）；200 太短（quote 被切斷）；1200 最差（無關文字稀釋分數）。golden quote 中位數僅 128 字元（289 個，90% 在 266 字元內）。

為了檢驗「切小讓訓練樣本與步數變多」的假設，用 400/100、`recall_k 120` 重跑雙塔（候選池約 48k 字，與 800 字相同）。步數不變，因為一步 16 句、可訓練句子固定 154 句；一個 quote 仍落在 1–2 段，正例也沒變多。

| 給 LLM 的字數（800 字段數 / 400 字段數） | 800 LOAO | 400 LOAO | 800 taketwo | 400 taketwo |
|---|---|---|---|---|
| 約 2.4k 字（3 / 6 段） | .25->.27 | .32->.37 | .25->.31 | .29->.27 |
| 約 4k 字（5 / 10 段） | .34->.36 | .37->.44 | .29->.40 | .37->.37 |
| 約 12.8k 字（16 / 32 段） | .51->.59 | .58->.62 | .65->.62 | .65->.65 |
| 約 48k 字（60 / 120 段） | .80->.80 | .81->.81 | .88->.88 | .92->.92 |

400 字在 LOAO 看起來較好，主因是 cosine 本身變好（同字數 .32 對 .25），不是訓練變好；taketwo 上雙塔在 400 字下沒有效果。

## 沒有解決的問題與下一步

1. **召回上限**：top-60 漏掉 20% 的 quote。先分析那些 quote 為什麼沒進來（切段、跨段、中英語意差距），再試 claim 翻成英文、多 query、BM25 hybrid。
2. **cross-encoder rerank**：能看到原文，不受「固定向量」限制。程式已支援，設 `RERANK_MODEL` 後用 `factcheck probe` 與 cosine 比 Recall@k。
3. **更多 golden 文章**：自訓練路線至少需要 10 篇以上，LOAO 才有參考價值。
4. **端到端**：段落長度（400 vs 800）要用 `probe` 搭配 `--top-k`、`--pad`（pad 要一起縮小，否則 400 字補完又變 800）確認，再決定是否改 `mark` 預設值。換段落長度後，雙塔要重新訓練。

## 注意

- 本文數字來自當時各次執行的輸出，這次整理時**沒有重新跑**腳本。
- 超參數（lr、epochs）是看 LOAO 結果挑的；唯一乾淨的驗證只有 taketwo 一篇。
- 早期兩個版本（listwise Transformer、16-token 雙塔）的腳本已被覆寫，只留下上面的數字；目前的 `train_rerank.py` 是 MLP 雙塔，有 `--loss pointwise`、`--test`、`--ks` 等選項。
