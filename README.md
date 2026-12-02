# Hybrid Neural-Lexical Retrieval & Calibrated QA with Conformal Abstention

[![CI](https://github.com/Stelioszapa/hybrid-rag-conformal/actions/workflows/ci.yml/badge.svg)](https://github.com/Stelioszapa/hybrid-rag-conformal/actions)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

*Implemented: July 2026 | Published: November 2026*

An end-to-end **Retrieval-Augmented Generation** system for question answering over technical / scientific text that
**refuses to answer when the evidence is insufficient**, with *distribution-free, finite-sample guarantees* on how
often it answers without grounding.

* **Hybrid retrieval** - BM25 (sparse) + FAISS-HNSW over BGE/E5 bi-encoder embeddings, fused with **Reciprocal Rank
  Fusion** or a weighted linear combination.
* **Cross-encoder reranking** - top-`k=50` candidates re-scored down to `k'=5` passages, with latency/quality trade-off.
* **Composite non-conformity score** - reranker relevance + reranker margin + generator token entropy (or
  self-consistency) + NLI entailment.
* **Split conformal abstention** - three calibrators: *False-Answer-Rate control*, *coverage of grounded answers*, and
  *selective-risk control* (Learn-then-Test).
* **Zero-leakage protocol** - disjoint validation / calibration / test *query* splits, enforced at runtime, plus a
  controlled 20 % *unanswerable* stress test (evidence deleted from the corpus).
* **Evaluation harness** - Recall@k, MRR@10, nDCG@10, risk-coverage, AUROC, ECE, citation precision/recall,
  NLI faithfulness, bootstrap 95 % CIs, per-stage p50/p95/p99 latency and index memory footprint, automated error analysis.
* **76 `pytest` tests** (RRF maths, conformal guarantees on synthetic data, split isolation, output schemas, CLI).

---

## 1. Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline: indexing"]
        D[(Corpus >= 50k docs)] --> C["Chunker<br/>recursive / semantic<br/>256 vs 512 tok + overlap"]
        C --> B["BM25 index<br/>(sparse CSR)"]
        C --> E["Bi-encoder<br/>BGE / E5"] --> H["FAISS HNSW<br/>(dense)"]
    end
    subgraph ONLINE["Online: per query"]
        Q([Query]) --> B2["BM25 top-100"]
        Q --> H2["Dense top-100"]
        B --> B2
        H --> H2
        B2 --> F["Fusion<br/>RRF / linear"]
        H2 --> F
        F -->|"k = 50"| R["Cross-Encoder<br/>reranker"]
        R -->|"k' = 5"| G["Generator<br/>(flan-T5) + token entropy"]
        G --> N["NLI verifier<br/>P(entail)"]
        R --> S
        G --> S
        N --> S["Composite non-conformity<br/>score s(x)"]
        S --> T{"s(x) vs. conformal<br/>threshold q̂"}
        T -->|"accept"| A([Answer + citations])
        T -->|"reject"| X([Abstain])
    end
    subgraph CAL["Calibration (cal split only)"]
        K["cal queries"] --> S2["scores + grounding labels"] --> Q2["Split conformal<br/>q̂(α)"]
    end
    Q2 -.-> T
```

### Repository layout

```
configs/                 YAML experiment configs (default, synthetic smoke, scifact_50k, fiqa) with inheritance
src/
  cli.py                 CLI entrypoint  (python -m src.cli <command>)
  workflow.py            stage orchestration: prepare -> tune -> index -> run -> calibrate -> evaluate
  pipeline.py            RAGPipeline: one self-contained record per query (rankings, answer, signals, timings)
  data/                  loaders.py (BEIR + distractors + synthetic), splits.py (zero-leakage splits, guards)
  indexing/              chunking.py, bm25.py, embedders.py, dense.py (FAISS HNSW), build.py
  retrieval/             fusion.py (RRF, linear), hybrid.py, reranker.py
  generation/            generator.py (flan-T5 + entropy / self-consistency), nli.py, citations.py
  conformal/             scores.py (composite score, weight fitting, Platt), calibration.py (far / coverage / LTT)
  evaluation/            metrics.py, evaluate.py, benchmark.py (latency/memory), tuning.py, report.py
tests/                   76 unit + integration tests
scripts/                 download_data.py, update_readme.py
```

---

## 2. Quick start

```bash
git clone https://github.com/Stelioszapa/hybrid-rag-conformal && cd hybrid-rag-conformal
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core + tests (offline stub models)
make test                          # 76 tests, ~5 s
make smoke                         # full pipeline on a synthetic corpus, no downloads, ~30 s
```

### Real experiment (SciFact + 50k distractors, pretrained models)

```bash
pip install -e ".[dev,models]"     # torch, transformers, sentence-transformers
python scripts/download_data.py scifact trec-covid
python -m src.cli all -c configs/scifact_50k.yaml          # or: make reproduce
python scripts/update_readme.py results/scifact_50k        # paste the generated tables into this README
```

Stages can also be run individually (all artifacts land in `output_dir`):

```bash
python -m src.cli prepare   -c configs/scifact_50k.yaml    # splits + unanswerable injection
python -m src.cli tune      -c configs/scifact_50k.yaml    # VALIDATION-ONLY: chunk 256 vs 512, RRF k, linear alpha
python -m src.cli index     -c configs/scifact_50k.yaml
python -m src.cli run       -c configs/scifact_50k.yaml    # per-query records for val / cal / test
python -m src.cli calibrate -c configs/scifact_50k.yaml    # weights+Platt on val, thresholds on cal
python -m src.cli evaluate  -c configs/scifact_50k.yaml    # test metrics, REPORT.md, risk_coverage.png
python -m src.cli ask       -c configs/scifact_50k.yaml --mode far --alpha 0.10 "Does vitamin D reduce infection risk?"
```

Any config key can be overridden: `--set chunking.size=512 --set retrieval.fusion=linear`.

### Datasets

| Config | Corpus | Queries with official qrels | Notes |
|---|---|---|---|
| `scifact_50k.yaml` (main) | BEIR/SciFact (5,183 abstracts) **+ 50,000 BEIR/TREC-COVID abstracts as distractors** -> ~55k docs | 1,109 claims (train+test qrels merged; project splits are re-drawn) | scientific domain; distractors are *unjudged* for the SciFact queries (standard approximation) |
| `fiqa.yaml` | BEIR/FiQA-2018, 57,638 docs | 6,648 queries (train+dev+test) | natural >= 50k corpus, financial QA |
| `synthetic.yaml` | generated, ~1.3k docs | 1,200 | offline smoke test with stub models |

> BEIR's *original* SciFact corpus has only 5k documents, so the 50k requirement is met by distractors from a second
> scientific corpus. Any other BEIR dataset works by changing `data.name` (NQ, SCIDOCS, ...).

---

## 3. Experimental protocol

**Splits (query-level, deterministic, seed-controlled).** `val 20 %` / `cal 40 %` / `test 40 %`.

| Split | May be used for | Must never be used for |
|---|---|---|
| `val` | chunk size, RRF `k`, linear `alpha`, **composite-score weights**, Platt map (ECE) | thresholds |
| `cal` | conformal thresholds `q̂` (**only**) | any tuning |
| `test` | final evaluation | any fitting |

Identical query texts are kept in the same split. Leakage is prevented *structurally* (`require_split` guards raise
`LeakageError` when `tune_retrieval` receives a non-`val` split, when `calibrate_all` receives non-`cal` records, or when
`abstention_eval` receives non-`test` records) and *audited* by `assert_no_leakage` and the test-suite.

**Unanswerable stress test.** In every split, 20 % of the queries are made unanswerable by **deleting all of their
relevant documents from the corpus before indexing**. Only queries whose evidence is relevant to no other query are
eligible, so no answerable query loses evidence.

**Grounding label** (the target of abstention). For every query the pipeline answers; the answer is

* `good` (grounded) iff the query is answerable **and** a gold relevant document is among the `k'=5` passages given to
  the generator;
* `bad` (ungrounded) otherwise - the query is unanswerable, *or* the evidence was missed by retrieval/reranking, so any
  answer cannot be supported by gold evidence.

The label is computed from retrieval ground truth only, never from the NLI score, so the score is not "tested against
itself".

---

## 4. Mathematical formulation

### 4.1 Fusion

For rankings $r_1, r_2$ (BM25, dense) over chunks, **Reciprocal Rank Fusion**:

$$\mathrm{RRF}(d)=\sum_{i} \frac{w_i}{k+\mathrm{rank}_i(d)},\qquad k=60 \text{ (tuned on val)}.$$

**Weighted linear fusion** with min-max normalised scores, $\tilde s_i(d)=\frac{s_i(d)-\min s_i}{\max s_i-\min s_i}$ (0 if absent):

$$S(d)=(1-\alpha)\,\tilde s_{\mathrm{BM25}}(d)+\alpha\,\tilde s_{\mathrm{dense}}(d).$$

Chunk rankings are collapsed to document rankings by max-pooling before computing retrieval metrics.

### 4.2 Composite non-conformity score

With top-two cross-encoder logits $r_1\ge r_2$, mean generator token entropy $\bar H$ (nats), NLI entailment
$p_{\mathrm{ent}}=\max_j P(\text{entail}\mid c_j\Rightarrow a)$ and optional self-consistency $\mathrm{SC}\in[0,1]$:

$$
\begin{aligned}
f_{\mathrm{rel}} &= 1-\sigma(r_1), & f_{\mathrm{marg}} &= 1-\sigma(r_1-r_2),\\
f_{\mathrm{ent}} &= 1-e^{-\bar H}, & f_{\mathrm{nli}} &= 1-p_{\mathrm{ent}}, \quad f_{\mathrm{sc}}=1-\mathrm{SC},
\end{aligned}
\qquad
s(x)=\sum_i w_i f_i(x),\quad w_i\ge 0,\ \sum_i w_i=1 .
$$

Large $s$ = *less* trustworthy. The weights $w$ are the (normalised) solution of a class-balanced, L2-regularised,
**non-negative logistic regression** predicting "ungrounded" **on the validation split only**.

### 4.3 Split conformal abstention

Let $s_1,\dots,s_n$ be calibration scores and $y_i\in\{\text{good},\text{bad}\}$ the grounding labels. The system answers iff
$\mathrm{accept}(s)$. Exchangeability of calibration and test queries is the only assumption.

**(a) `far` - False Answer Rate control (primary).** Sort the *bad* calibration scores
$b_{(1)}\le\dots\le b_{(m)}$, set $k=\lfloor \alpha(m+1)\rfloor$ and $\hat q=b_{(k)}$; answer iff $s<\hat q$. Then

$$\Pr\big(\text{answer}\mid \text{ungrounded}\big)\le \tfrac{k}{m+1}\le\alpha .$$

Equivalently, with the conformal p-value $p(s)=\frac{1+\#\{i:\,b_i\le s\}}{m+1}$ for $H_0$: "ungrounded", answer iff $p(s)\le\alpha$.
*Proof sketch:* a new ungrounded score is exchangeable with $b_1..b_m$, so its rank among the $m+1$ values is uniform and
$\Pr(\text{rank}\le k)\le k/(m+1)$; ties only make the strict inequality $s<\hat q$ more conservative. If $m<1/\alpha-1$ the rule
abstains always ($\hat q=-\infty$).

**(b) `coverage` - standard split conformal on grounded answers.** With good calibration scores $g_{(1)}\le\dots\le g_{(n)}$ and
$\hat q=g_{(\lceil (n+1)(1-\alpha)\rceil)}$, answer iff $s\le\hat q$:

$$\Pr\big(\text{answer}\mid \text{grounded}\big)\ge 1-\alpha .$$

**(c) `risk` - selective risk $\Pr(\text{ungrounded}\mid\text{answered})\le\alpha$** via Learn-then-Test (Bates et al., 2021):
fixed-sequence testing over a data-independent grid of thresholds $t$, rejecting $H_t:R(t)>\alpha$ with the binomial-tail
p-value $\Pr[\mathrm{Bin}(n_t,\alpha)\le k_t]\le\delta$; guarantee holds with probability $\ge 1-\delta$ over the calibration draw.

> The guarantees are **marginal over the calibration draw**: a single finite test split can miss a target by sampling noise.
> The report therefore also lists (i) bootstrap CIs and a "CI consistent" flag, and (ii) a **re-split experiment** (200 random
> cal/test partitions of the pooled cal+test queries) whose *mean* FAR / coverage should respect the targets.

### 4.4 Metrics

* Retrieval: Recall@k, MRR@10, nDCG@10 (linear gains, trec_eval convention) on answerable queries; paired-bootstrap
  relative nDCG@10 gain (%).
* Detection: AUROC of $s$ for *unanswerable* and for *ungrounded* queries; AURC (area under risk-coverage).
* Calibration: ECE (10 equal-width bins) of $P(\text{good})$ with raw confidence $1-s$ and a Platt map fitted on val.
* Generation: citation precision (cited docs that are gold) / recall (gold docs *available in the context* that are cited),
  NLI faithfulness (max entailment over cited passages). Citations come from NLI attribution ($p\ge\tau$) or generator `[n]` markers.
* All point estimates carry **95 % percentile-bootstrap CIs** (1,000 resamples over queries).

---

## 5. Results

### 5.0 Real run: retrieval on SciFact + 50k distractors

Setup: BEIR SciFact (official qrels, 1,109 claims) + 50,000 TREC-COVID abstracts as distractors; 54,933 documents after
removing the evidence of the 20% unanswerable queries; splits val 222 / cal 444 / test 443. Models: `BAAI/bge-base-en-v1.5`,
`BAAI/bge-reranker-base`. Chunk size (256 vs 512) and fusion (RRF vs linear, `alpha`) were selected on the **validation split
only** (picked: 256 tokens, linear fusion, alpha = 0.7). Held-out test split, 354 answerable queries, 95% bootstrap CIs:

| System | Recall@10 | Recall@50 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.725 [0.676, 0.770] | 0.820 [0.779, 0.859] | 0.584 [0.536, 0.631] | 0.614 [0.567, 0.660] |
| Dense (HNSW) | 0.861 [0.827, 0.894] | 0.917 [0.888, 0.944] | 0.691 [0.653, 0.731] | 0.729 [0.693, 0.766] |
| Hybrid (RRF) | 0.825 [0.786, 0.861] | 0.916 [0.889, 0.943] | 0.673 [0.633, 0.713] | 0.705 [0.666, 0.742] |
| **Hybrid (linear)** | 0.854 [0.819, 0.888] | 0.920 [0.893, 0.946] | 0.716 [0.676, 0.754] | **0.746 [0.709, 0.781]** |
| Hybrid + cross-encoder | 0.808 [0.768, 0.848] | 0.920 [0.893, 0.946] | 0.670 [0.626, 0.712] | 0.696 [0.656, 0.735] |

Paired-bootstrap relative nDCG@10 gain of **Hybrid (linear)**: **+21.5% vs BM25** [16.2, 28.2], +2.4% vs dense [0.7, 4.3],
+5.8% vs RRF [3.0, 8.9]. Index: 52,060 chunks, 268 MB on disk (BM25 34 MB + HNSW 166 MB + chunks).

Negative result, reported as measured: the off-the-shelf `bge-reranker-base` cross-encoder *lowered* nDCG@10 on this data
(-6.7% vs Hybrid linear [-9.9, -3.7]); it is still used as the relevance signal in the abstention score (single-signal AUROC
for ungrounded-answer detection 0.78).

> The generation, NLI-faithfulness and conformal-abstention tables of the real run are being regenerated after a prompt
> fix (the first run's generator emitted bare citation markers, which invalidated the entropy/NLI signals). They will be added
> here with `python scripts/update_readme.py results/scifact_50k`. Everything below the next line is the offline smoke test.


> **Read this first.** The block below is the *offline smoke test*: synthetic corpus, deterministic **stub** models
> (hashing embedder, lexical reranker, extractive generator, token-overlap NLI). It verifies that the whole pipeline,
> splits, conformal calibration and evaluation harness work end-to-end - it says **nothing** about BGE / cross-encoder /
> flan-T5 performance. Run `make reproduce` and `python scripts/update_readme.py results/scifact_50k` to replace it with
> the real SciFact+50k numbers (with the same tables, CIs and error analysis).

<!-- RESULTS:START -->
_Auto-generated from `results/synthetic/REPORT.md` by `scripts/update_readme.py`._

Dataset: `synthetic`; splits (queries): {'val': 240, 'cal': 480, 'test': 480}; bootstrap: 1000 resamples, 95% percentile CI.

#### 1. Retrieval (held-out test, 384 answerable queries)

| System | Recall@10 | Recall@50 | Recall@100 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | 0.740 [0.695, 0.781] | 0.760 [0.719, 0.800] | 0.789 [0.747, 0.828] | 0.730 [0.688, 0.774] | 0.732 [0.689, 0.774] |
| Dense (HNSW) | 0.867 [0.833, 0.898] | 0.922 [0.893, 0.945] | 0.943 [0.917, 0.964] | 0.776 [0.738, 0.812] | 0.798 [0.762, 0.831] |
| Hybrid (RRF) | 0.773 [0.732, 0.812] | 0.883 [0.852, 0.914] | 0.924 [0.896, 0.948] | 0.748 [0.706, 0.788] | 0.754 [0.712, 0.794] |
| Hybrid (linear) | 0.854 [0.820, 0.885] | 0.911 [0.883, 0.938] | 0.930 [0.904, 0.951] | 0.791 [0.754, 0.827] | 0.806 [0.770, 0.839] |
| Hybrid + Cross-Encoder | 0.854 [0.820, 0.885] | 0.911 [0.883, 0.938] | 0.911 [0.883, 0.938] | 0.794 [0.756, 0.829] | 0.808 [0.772, 0.842] |

Relative nDCG@10 gain of Hybrid + Cross-Encoder (paired bootstrap, %):

| vs | gain % [95% CI] |
|---|---|
| BM25 | +10.3 [+7.3, +13.9] |
| Dense (HNSW) | +1.3 [-0.1, +2.9] |
| Hybrid (RRF) | +7.2 [+4.8, +10.0] |

#### 2. Uncertainty & abstention (test: n=480, unanswerable=96, grounded=316, ungrounded=164)

| Metric | value [95% CI] |
|---|---|
| AUROC, unanswerable detection | 0.870 [0.843, 0.893] |
| AUROC, ungrounded-answer detection | 0.939 [0.918, 0.959] |
| AURC (risk-coverage area, lower=better) | 0.084 [0.065, 0.107] |
| ECE, raw confidence 1-s | 0.159 [0.136, 0.184] |
| ECE, Platt-calibrated (fit on val) | 0.051 [0.033, 0.078] |

AUROC (ungrounded) per individual signal: rerank_relevance=0.939, rerank_margin=0.943, token_entropy=0.939

Composite weights (fit on val): rerank_relevance=0.44, rerank_margin=0.35, token_entropy=0.20, nli_non_entailment=0.00, self_inconsistency=0.00

##### Conformal guarantees on the held-out test split

| mode | alpha | threshold | answer rate | P(answer\|grounded) | P(answer\|ungrounded)=FAR | P(ungrounded\|answered) | point target met | CI consistent |
|---|---|---|---|---|---|---|---|---|
| far | 0.05 | 0.473 | 58.3% [54.0, 62.9] | 88.6% [85.2, 92.1] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | yes | yes |
| far | 0.10 | 0.473 | 58.3% [54.0, 62.9] | 88.6% [85.2, 92.1] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | yes | yes |
| far | 0.15 | 0.668 | 65.2% [61.3, 69.6] | 89.9% [86.4, 93.2] | 17.7% [12.1, 23.8] | 9.3% [6.1, 12.6] | NO | yes |
| coverage | 0.05 | 0.668 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 34.2% [29.8, 38.3] | yes | yes |
| coverage | 0.10 | 0.668 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 34.2% [29.8, 38.3] | yes | yes |
| coverage | 0.15 | 0.172 | 58.1% [53.7, 62.7] | 88.3% [84.8, 91.9] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | yes | yes |
| risk | 0.05 | 0.472 | 58.3% [54.0, 62.9] | 88.6% [85.2, 92.1] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | yes | yes |
| risk | 0.10 | 0.668 | 65.2% [61.3, 69.6] | 89.9% [86.4, 93.2] | 17.7% [12.1, 23.8] | 9.3% [6.1, 12.6] | yes | yes |
| risk | 0.15 | 0.668 | 65.2% [61.3, 69.6] | 89.9% [86.4, 93.2] | 17.7% [12.1, 23.8] | 9.3% [6.1, 12.6] | yes | yes |

`far`: target FAR <= alpha; `coverage`: target P(answer|grounded) >= 1-alpha; `risk` (LTT): target P(ungrounded|answered) <= alpha w.p. >= 1-delta. The guarantees are *marginal* over the draw of the calibration set, so one finite test split can miss a target by sampling noise (hence the CI-consistency column and the re-split experiment below).

##### Marginal guarantee check: 200 random re-splits of cal+test (n_cal=480, pool=960)

| mode@alpha | mean P(answer\|grounded) | mean FAR | mean P(ungrounded\|answered) | frac. trials risk<=alpha |
|---|---|---|---|---|
| far@0.05 | 0.878 | 0.000 | 0.000 | 1.00 |
| far@0.10 | 0.877 | 0.000 | 0.000 | 1.00 |
| far@0.15 | 0.881 | 0.049 | 0.024 | 1.00 |
| coverage@0.05 | 1.000 | 1.000 | 0.327 | 0.00 |
| coverage@0.10 | 0.980 | 0.869 | 0.285 | 0.14 |
| coverage@0.15 | 0.876 | 0.001 | 0.001 | 1.00 |
| risk@0.05 | 0.878 | 0.000 | 0.000 | 1.00 |
| risk@0.10 | 0.881 | 0.073 | 0.037 | 0.97 |
| risk@0.15 | 0.888 | 0.157 | 0.079 | 1.00 |

#### 3. Generation & faithfulness (answerable test queries, n=384)

| Metric | value [95% CI] |
|---|---|
| Citation precision | 0.763 [0.723, 0.803] |
| Citation recall | 0.934 [0.902, 0.959] |
| NLI faithfulness (cited passages) | 1.000 [1.000, 1.000] |
| Max NLI entailment (context) | 1.000 [1.000, 1.000] |

Faithfulness of answers that survive abstention (alpha=0.10):

| mode | answered | NLI faithfulness | citation precision |
|---|---|---|---|
| far | 280 | 1.000 [1.000, 1.000] | 0.993 [0.986, 0.998] |
| coverage | 384 | 1.000 [1.000, 1.000] | 0.763 [0.723, 0.803] |
| risk | 299 | 1.000 [1.000, 1.000] | 0.936 [0.908, 0.962] |

#### 4. Systems benchmark

| Stage | n | mean ms | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|
| bm25 | 475 | 0.09 | 0.09 | 0.09 | 0.10 |
| dense_encode | 475 | 0.10 | 0.10 | 0.11 | 0.11 |
| dense_search | 475 | 0.09 | 0.09 | 0.09 | 0.09 |
| fusion | 475 | 0.13 | 0.13 | 0.13 | 0.13 |
| rerank | 475 | 0.89 | 0.89 | 0.93 | 0.94 |
| generation | 475 | 0.12 | 0.12 | 0.13 | 0.13 |
| nli | 475 | 0.07 | 0.07 | 0.08 | 0.08 |
| retrieval (bm25+dense+fusion) | 475 | 0.41 | 0.40 | 0.41 | 0.42 |
| end_to_end | 475 | 1.49 | 1.49 | 1.54 | 1.56 |

| Footprint | value |
|---|---|
| n_docs | 1260 |
| n_chunks | 1260 |
| bm25_index_mb | 0.2 |
| dense_index_mb | 2.8 |
| raw_embeddings_mb | 2.5 |
| index_disk_mb | 4.1 |
| index_build_rss_delta_mb | 0.2 |
| dense_backend | hnsw |
| model_mb.reranker | n/a |
| model_mb.generator | n/a |
| model_mb.nli | n/a |
| model_mb.embedder | n/a |

#### 5. Error analysis (operating point: far, alpha=0.1)

| Category | count |
|---|---|
| retrieval_miss | 34 |
| rerank_loss | 34 |
| unanswerable_answered | 0 |
| evidence_missing_answered | 0 |
| over_abstention | 36 |
| correct_abstention | 164 |
| grounded_answered | 280 |

**retrieval_miss** (lowest-score examples)

- `q1022` s=0.473 - *What is the melting point of juusilro?* -> "The melting point of siljurtuk is 57 units." (gold: ['d1006'], top: d1029)
- `q1098` s=0.473 - *What is the melting point of zenquifen?* -> "Properties of zenquami The melting point of zenquami is 347 units." (gold: ['d638'], top: d1363)
- `q1135` s=0.473 - *What is the melting point of dexnrhom?* -> "Properties of dexroro The melting point of dexroro is 481 units." (gold: ['d695'], top: d1336)

**rerank_loss** (lowest-score examples)

- `q1007` s=0.473 - *What is the melting point of kifenbra?* -> "The melting point of lorobra is 281 units." (gold: ['d119'], top: d1470)
- `q226` s=0.473 - *What is the melting point of rovtuk?* -> "The melting point of siljurtuk is 57 units." (gold: ['d1422'], top: d1029)
- `q230` s=0.473 - *What is the melting point of juruomjur?* -> "The melting point of siljurtuk is 57 units." (gold: ['d1276'], top: d1029)

**over_abstention** (lowest-score examples)

- `q1092` s=0.473 - *What is the melting point of teklota?* -> "The melting point of tuklota is 215 units." (gold: ['d1490'], top: d1490)
- `q262` s=0.473 - *What is the melting point of tkhomsil?* -> "The melting point of homsilpri is 258 units." (gold: ['d571'], top: d15)
- `q413` s=0.473 - *What is the melting point of nortanr?* -> "The melting point of siljurtuk is 57 units." (gold: ['d332'], top: d1029)

![risk-coverage](results/synthetic/risk_coverage.png)

<!-- RESULTS:END -->

### Reading the error analysis

`REPORT.md` section 5 splits failures into: **retrieval_miss** (gold not in the 50 candidates), **rerank_loss** (gold in the 50
but not in the final 5), **unanswerable_answered / evidence_missing_answered** (false answers that passed the gate - the
quantity bounded by the `far` mode), **over_abstention** (grounded answers rejected - the price paid for the guarantee), with the
lowest-score (most confident) examples of each.

### Systems benchmark

`REPORT.md` section 4 reports p50/p95/p99 latency (ms) per stage (BM25, query embedding, FAISS search, fusion, reranker, generator,
NLI) over the test queries (first 5 dropped as warm-up; queries are processed one at a time, batch size 1), plus BM25 / HNSW /
raw-embedding sizes, on-disk index size, build-time RSS delta and parameter memory of each neural model. On GPU, add
`torch.cuda.synchronize()` around stages if you need strictly isolated timings.

---

## 6. Configuration highlights (`configs/default.yaml`)

| Key | Meaning |
|---|---|
| `chunking.{strategy,size,overlap}` | `recursive` or `semantic`; window 256 vs 512 (selected on val by `tune`) |
| `indexing.dense.{embedder,model,hnsw}` | `hashing` (offline) or `sentence-transformers` (BGE/E5 prefixes handled automatically) |
| `retrieval.{fusion,rrf_k,linear_alpha,k,k_final}` | fusion type and parameters; `k=50 -> k'=5` |
| `reranker.backend`, `generator.backend`, `nli.backend` | stub (`lexical`/`extractive`/`overlap`) or real (`cross-encoder`/`seq2seq`/`hf`) |
| `generator.self_consistency` | sampling-based consistency feature as alternative / complement to token entropy |
| `conformal.{alphas,modes,weights,delta}` | `alpha in {0.05,0.10,0.15}`; `far`/`coverage`/`risk`; learned or equal weights |
| `evaluation.bootstrap.n`, `resplit_trials` | CI resamples; re-split guarantee check |

---

## 7. Testing

```bash
pytest                      # 76 tests
pytest --cov=src            # coverage
```

Covered: RRF exact formula / weights / duplicates / ordering; linear fusion; chunk-size, offsets, overlap and metadata invariants;
BM25 against the closed-form Okapi formula; HNSW recall vs exact search; metric values (Recall, MRR, nDCG, AUROC, ECE, risk-coverage,
bootstrap); **split-conformal coverage and FAR bounds on synthetic data (including heavy ties)**, LTT risk control, p-value equivalence,
weight fitting; **split disjointness, unanswerable-evidence removal, shared-evidence safety, duplicate-text isolation, runtime leakage
guards**; record / `metrics.json` / calibration schemas and determinism; CLI (`all`, `ask`) and config inheritance.

---

## 8. Limitations & honest notes

* **Labels.** "Grounded" means *gold evidence in the context*, not "the answer string is correct" (BEIR has document-level judgments only).
  For datasets with answer strings (e.g. NQ) add an answer-correctness term to `good` in `src/pipeline.py`.
* **Distractors** from TREC-COVID are unjudged for SciFact queries; a few could be relevant, which slightly *under*-estimates retrieval quality.
* **Exchangeability.** Guarantees need calibration and deployment queries to be exchangeable; under domain shift recalibrate.
* **Token counting** uses whitespace tokens unless `chunking.tokenizer` is set (e.g. to the embedder's tokenizer). SciFact abstracts are
  short, so 256 vs 512 changes few chunks there; the ablation is more informative on long-document corpora.
* **Stub models** exist for offline reproducibility and CI. The real-model backends (`sentence-transformers`, `transformers` cross-encoder /
  flan-T5 / NLI) are thin wrappers but were not exercised in the offline CI environment; run `make reproduce` on a machine with the
  models available (GPU recommended: flan-T5-large + DeBERTa NLI + cross-encoder over ~1.1k queries).
* The `far` guarantee controls $\Pr(\text{answer}\mid\text{ungrounded})$; it is *not* the same as $\Pr(\text{ungrounded}\mid\text{answered})$
  (use `risk` mode for the latter).

---

## 9. CV snippet (fill in after your run)

* **Hybrid RAG & Conformal Abstention Engine** | *Python, PyTorch, FAISS, Hugging Face, pytest*
  * Built an end-to-end hybrid retrieval and question-answering pipeline combining BM25, FAISS-HNSW dense embeddings, Reciprocal Rank Fusion and
    cross-encoder reranking over 55k scientific documents, improving nDCG@10 by **+X %** over lexical and dense baselines (paired-bootstrap 95 % CI).
  * Formulated a composite non-conformity score (reranker margin, token entropy, NLI entailment) with split conformal prediction to bound the
    false-answer rate at alpha = 0.10, achieving **X %** empirical coverage and **0.XX** AUROC on unanswerable-query rejection.
  * Profiled p50/p95/p99 latency and index memory per stage, backed by a 76-test `pytest` suite verifying conformal guarantees and split isolation.

## References

Cormack, Clarke & Buettcher (2009) *Reciprocal Rank Fusion*; Thakur et al. (2021) *BEIR*; Wadden et al. (2020) *SciFact*; Vovk, Gammerman & Shafer (2005)
*Algorithmic Learning in a Random World*; Angelopoulos & Bates (2021) *A Gentle Introduction to Conformal Prediction*; Bates et al. (2021)
*Distribution-Free, Risk-Controlling Prediction Sets / Learn then Test*; Xiao et al. (2023) *C-Pack (BGE)*; Wang et al. (2022) *E5*; Geifman & El-Yaniv (2017) *Selective Classification*.

## License

MIT - see [LICENSE](LICENSE).
