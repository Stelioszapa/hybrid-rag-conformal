# Results - `synthetic-smoke`

Dataset: `synthetic`; splits (queries): {'val': 240, 'cal': 480, 'test': 480}; bootstrap: 1000 resamples, 95% percentile CI.

## 1. Retrieval (held-out test, 384 answerable queries)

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

## 2. Uncertainty & abstention (test: n=480, unanswerable=96, grounded=316, ungrounded=164)

| Metric | value [95% CI] |
|---|---|
| AUROC, unanswerable detection | 0.870 [0.843, 0.893] |
| AUROC, ungrounded-answer detection | 0.939 [0.918, 0.959] |
| AURC (risk-coverage area, lower=better) | 0.084 [0.065, 0.107] |
| ECE, raw confidence 1-s | 0.159 [0.136, 0.184] |
| ECE, Platt-calibrated (fit on val) | 0.051 [0.033, 0.078] |

AUROC (ungrounded) per individual signal: rerank_relevance=0.939, rerank_margin=0.943, token_entropy=0.939

Composite weights (fit on val): rerank_relevance=0.44, rerank_margin=0.35, token_entropy=0.20, nli_non_entailment=0.00, self_inconsistency=0.00

### Conformal guarantees on the held-out test split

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

### Marginal guarantee check: 200 random re-splits of cal+test (n_cal=480, pool=960)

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

## 3. Generation & faithfulness (answerable test queries, n=384)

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

## 4. Systems benchmark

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

## 5. Error analysis (operating point: far, alpha=0.1)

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

![risk-coverage](risk_coverage.png)
