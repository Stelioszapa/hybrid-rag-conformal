"""Markdown report + risk-coverage figure."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from ..conformal.scores import FEATURE_NAMES
from . import metrics as M

SYS_LABEL = {"bm25": "BM25", "dense": "Dense (HNSW)", "hybrid_rrf": "Hybrid (RRF)",
             "hybrid_linear": "Hybrid (linear)", "hybrid_rerank": "Hybrid + Cross-Encoder"}


def _ci(d, digits=3):
    return f"{d['mean']:.{digits}f} [{d['lo']:.{digits}f}, {d['hi']:.{digits}f}]"


def _pct(d):
    return f"{100 * d['mean']:.1f}% [{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]"


def render_report(cfg, m: Dict) -> str:
    L = []
    L.append(f"# Results - `{cfg.get('name', 'run')}`\n")
    L.append(f"Dataset: `{cfg.data.get('name') or cfg.data.source}`; splits (queries): {m['splits']}; "
             f"bootstrap: {cfg.evaluation.get('bootstrap', {}).get('n', 1000)} resamples, 95% percentile CI.\n")
    # retrieval
    r = m["retrieval"]
    L.append(f"## 1. Retrieval (held-out test, {r['n_queries']} answerable queries)\n")
    L.append("| System | Recall@10 | Recall@50 | Recall@100 | MRR@10 | nDCG@10 |\n|---|---|---|---|---|---|")
    for s, row in r["table"].items():
        L.append(f"| {SYS_LABEL.get(s, s)} | " + " | ".join(_ci(row[k]) for k in
                 ("recall@10", "recall@50", "recall@100", "mrr@10", "ndcg@10") if k in row) + " |")
    L.append("\nRelative nDCG@10 gain of Hybrid + Cross-Encoder (paired bootstrap, %):\n")
    L.append("| vs | gain % [95% CI] |\n|---|---|")
    for b in ("bm25", "dense", "hybrid_rrf"):
        g = r["ndcg10_relative_gain_pct"].get(f"hybrid_rerank_vs_{b}")
        if g:
            L.append(f"| {SYS_LABEL[b]} | {g['mean']:+.1f} [{g['lo']:+.1f}, {g['hi']:+.1f}] |")
    # abstention
    a = m["abstention"]
    L.append(f"\n## 2. Uncertainty & abstention (test: n={a['n']}, unanswerable={a['n_unanswerable']}, "
             f"grounded={a['n_good']}, ungrounded={a['n_bad']})\n")
    L.append("| Metric | value [95% CI] |\n|---|---|")
    L.append(f"| AUROC, unanswerable detection | {_ci(a['auroc_unanswerable'])} |")
    L.append(f"| AUROC, ungrounded-answer detection | {_ci(a['auroc_ungrounded'])} |")
    L.append(f"| AURC (risk-coverage area, lower=better) | {_ci(a['aurc'])} |")
    L.append(f"| ECE, raw confidence 1-s | {_ci(a['ece_raw'])} |")
    L.append(f"| ECE, Platt-calibrated (fit on val) | {_ci(a['ece_platt'])} |")
    L.append("\nAUROC (ungrounded) per individual signal: " + ", ".join(
        f"{k}={v:.3f}" for k, v in a["auroc_by_feature"].items()) + "\n")
    L.append("Composite weights (fit on val): " + ", ".join(f"{k}={v:.2f}" for k, v in m["scorer_weights"].items()) + "\n")
    L.append("### Conformal guarantees on the held-out test split\n")
    L.append("| mode | alpha | threshold | answer rate | P(answer\\|grounded) | P(answer\\|ungrounded)=FAR | P(ungrounded\\|answered) | point target met | CI consistent |\n"
             "|---|---|---|---|---|---|---|---|---|")
    for mode, per in a["conformal"].items():
        for ak, row in per.items():
            c = row["ci"]
            L.append(f"| {mode} | {row['alpha']:.2f} | {row['threshold']:.3f} | {_pct(c['answer_rate'])} | "
                     f"{_pct(c['coverage_good'])} | {_pct(c['far_bad'])} | {_pct(c['selective_risk'])} | "
                     f"{'yes' if row['target_met'] else 'NO'} | {'yes' if row['target_consistent_with_ci'] else 'NO'} |")
    L.append("\n`far`: target FAR <= alpha; `coverage`: target P(answer|grounded) >= 1-alpha; "
             "`risk` (LTT): target P(ungrounded|answered) <= alpha w.p. >= 1-delta. The guarantees are *marginal* over the "
             "draw of the calibration set, so one finite test split can miss a target by sampling noise "
             "(hence the CI-consistency column and the re-split experiment below).\n")
    rs = m["resplit"]
    L.append(f"### Marginal guarantee check: {rs['n_trials']} random re-splits of cal+test "
             f"(n_cal={rs['n_cal']}, pool={rs['n_pool']})\n")
    L.append("| mode@alpha | mean P(answer\\|grounded) | mean FAR | mean P(ungrounded\\|answered) | frac. trials risk<=alpha |\n|---|---|---|---|---|")
    for k, v in rs["results"].items():
        L.append(f"| {k} | {v['mean_coverage_good']:.3f} | {v['mean_far_bad']:.3f} | "
                 f"{v['mean_selective_risk']:.3f} | {v['frac_trials_risk_le_alpha']:.2f} |")
    # generation
    g = m["generation"]
    L.append(f"\n## 3. Generation & faithfulness (answerable test queries, n={g['n']})\n")
    L.append("| Metric | value [95% CI] |\n|---|---|")
    for k, lab in (("citation_precision", "Citation precision"), ("citation_recall", "Citation recall"),
                   ("nli_faithfulness", "NLI faithfulness (cited passages)"), ("p_entail", "Max NLI entailment (context)")):
        L.append(f"| {lab} | {_ci(g[k])} |")
    L.append("\nFaithfulness of answers that survive abstention (alpha=0.10):\n")
    L.append("| mode | answered | NLI faithfulness | citation precision |\n|---|---|---|---|")
    for mode, v in g["by_mode_at_alpha"].items():
        L.append(f"| {mode} | {v['answered']} | {_ci(v['nli_faithfulness_answered'])} | {_ci(v['citation_precision_answered'])} |")
    # systems
    L.append("\n## 4. Systems benchmark\n")
    L.append("| Stage | n | mean ms | p50 ms | p95 ms | p99 ms |\n|---|---|---|---|---|---|")
    for st, v in m["latency_ms"].items():
        L.append(f"| {st} | {v['n']} | {v['mean']:.2f} | {v['p50']:.2f} | {v['p95']:.2f} | {v['p99']:.2f} |")
    f = m.get("footprint", {})
    if f:
        L.append("\n| Footprint | value |\n|---|---|")
        for k in ("n_docs", "n_chunks", "bm25_index_mb", "dense_index_mb", "raw_embeddings_mb", "index_disk_mb",
                  "index_build_rss_delta_mb", "dense_backend"):
            v = f.get(k)
            L.append(f"| {k} | {v:.1f} |" if isinstance(v, float) else f"| {k} | {v} |")
        for k, v in (f.get("model_mb") or {}).items():
            L.append(f"| model_mb.{k} | {'n/a' if v is None else f'{v:.1f}'} |")
    # errors
    e = m["errors"]
    L.append(f"\n## 5. Error analysis (operating point: {e['abstainer']['mode']}, alpha={e['abstainer']['alpha']})\n")
    L.append("| Category | count |\n|---|---|")
    for k, v in e["counts"].items():
        L.append(f"| {k} | {v} |")
    for k, exs in e["examples"].items():
        if not exs:
            continue
        L.append(f"\n**{k}** (lowest-score examples)\n")
        for x in exs[:3]:
            L.append(f"- `{x['qid']}` s={x['score']:.3f} - *{x['question'][:110]}* -> \"{x['answer'][:90]}\" (gold: {x['gold']}, top: {x['top_doc']})")
    L.append("\n![risk-coverage](risk_coverage.png)\n")
    return "\n".join(L)


def risk_coverage_plot(test_records, scorer, abstainers, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    F = np.array([r["features"] for r in test_records], float)
    s = scorer(F)
    good = np.array([r["good"] for r in test_records], bool)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cov, risk = M.risk_coverage_curve(s, ~good)
    ax[0].plot(cov, risk, lw=2, label=f"composite (AURC={M.aurc(s, ~good):.3f})")
    for j, n in enumerate(FEATURE_NAMES):
        if F[:, j].std() > 0:
            c, rk = M.risk_coverage_curve(F[:, j], ~good)
            ax[0].plot(c, rk, lw=1, alpha=0.6, label=n)
    ax[0].axhline((~good).mean(), color="gray", ls=":", label="answer everything")
    for mode, mk in (("far", "o"), ("risk", "s"), ("coverage", "^")):
        for ak, ab in abstainers.get(mode, {}).items():
            st = M.selective_stats(ab.accept(s), good)
            if st["selective_risk"] == st["selective_risk"]:
                ax[0].scatter([st["answer_rate"]], [st["selective_risk"]], marker=mk, color="k", zorder=5)
    ax[0].set_xlabel("coverage (fraction answered)"); ax[0].set_ylabel("selective risk P(ungrounded | answered)")
    ax[0].set_title("Risk-coverage (markers: conformal operating points)"); ax[0].legend(fontsize=7)
    ax[1].hist(s[good], bins=30, alpha=0.6, label="grounded", density=True)
    ax[1].hist(s[~good], bins=30, alpha=0.6, label="ungrounded / unanswerable", density=True)
    for ak, ab in abstainers.get("far", {}).items():
        if np.isfinite(ab.threshold):
            ax[1].axvline(ab.threshold, color="k", ls="--", lw=0.8)
    ax[1].set_xlabel("non-conformity score s(x)"); ax[1].set_title("Score distributions (dashed: FAR thresholds)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
