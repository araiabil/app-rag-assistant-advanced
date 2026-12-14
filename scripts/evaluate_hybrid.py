python3 -m pytest -q
python3 -m scripts.evaluate_hybridpython3 -m pytest -q
python3 -m scripts.evaluate_hybrid"""Compare the hybrid pipeline with BM25 and append an evaluation report."""

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone

from rag.hybrid import DEFAULT_MIN_SCORE, EMBEDDING_MODEL, RERANKER_MODEL, HybridRetriever
from rag.retrieval import Retriever
from scripts.evaluate import (
    DOCUMENTS, K, OUT_OF_SCOPE, QUERIES, REPORT, ROOT, SEED, bootstrap, fmt,
    load_data, mean, percentile, score_query, sha256,
)


def evaluate(documents, queries, negatives, min_score):
    retrievers = {
        "baseline": Retriever(documents, "baseline"),
        "enhanced": HybridRetriever(documents, min_score=min_score),
    }
    rows = []
    for query in queries:
        row = {"id": query["id"], "condition": query["condition"], "relevant": query["relevant"]}
        for mode, retriever in retrievers.items():
            start = time.perf_counter_ns()
            hits = retriever.search(query["query"], K)
            row[mode] = {
                **score_query(query["relevant"], hits),
                "retrieved": [hit.document_id for hit in hits],
                "latency_ms": (time.perf_counter_ns() - start) / 1_000_000,
            }
        rows.append(row)
    negative_rows = []
    for query in negatives:
        row = {"id": query["id"]}
        for mode, retriever in retrievers.items():
            row[mode] = [hit.document_id for hit in retriever.search(query["query"], K)]
        negative_rows.append(row)
    return rows, negative_rows


def render(rows, negatives, min_score, samples):
    lines = [
        f"## Hybrid measurement run — {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        f"Python {platform.python_version()}; {len(rows)} in-scope and {len(negatives)} "
        f"out-of-scope queries; top-k={K}; {samples:,} paired topic-cluster bootstrap "
        f"replicates, seed {SEED}.",
        "",
        f"Embedding: `{EMBEDDING_MODEL}`; reranker: `{RERANKER_MODEL}`; "
        f"cross-encoder minimum logit: {min_score:.2f}; candidate limit: 12. "
        "Baseline is current BM25 with stop-word filtering; hybrid combines enhanced BM25 "
        "and vector retrieval using reciprocal rank fusion, then reranks and filters.",
        "",
        "| Input | SHA-256 |",
        "|---|---|",
    ]
    for path in (DOCUMENTS, QUERIES, OUT_OF_SCOPE, ROOT / "rag" / "retrieval.py",
                 ROOT / "rag" / "hybrid.py", ROOT / "scripts" / "evaluate.py", ROOT / "scripts" / "evaluate_hybrid.py"):
        lines.append(f"| `{path.relative_to(ROOT)}` | `{sha256(path)}` |")
    lines += ["", "| Condition | n | Mode | Hit@1 | Recall@3 |",
              "|---|---:|---|---:|---:|"]
    for condition in ["all"] + sorted({row["condition"] for row in rows}):
        subset = rows if condition == "all" else [row for row in rows if row["condition"] == condition]
        for mode in ("baseline", "enhanced"):
            label = "BM25" if mode == "baseline" else "hybrid + reranker"
            lines.append(f"| {condition} | {len(subset)} | {label} | "
                         f"{fmt(mean(subset, mode, 'hit@1'))} | {fmt(mean(subset, mode, 'recall@3'))} |")
    lines += ["", "| Metric | Absolute change (pp) | Relative change | 95% relative CI |",
              "|---|---:|---:|---:|"]
    for metric in ("hit@1", "recall@3"):
        baseline = mean(rows, "baseline", metric)
        change = mean(rows, "enhanced", metric) - baseline
        ci = bootstrap(rows, metric, samples)["relative"]
        relative = fmt(change / baseline) if baseline else "undefined"
        interval = f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else "undefined"
        lines.append(f"| {metric} | {change * 100:+.2f} | {relative} | {interval} |")
    lines += ["", "| Mode | Out-of-scope false-match rate | False-match IDs | p50 latency (ms) | p95 latency (ms) |",
              "|---|---:|---|---:|---:|"]
    for mode in ("baseline", "enhanced"):
        label = "BM25" if mode == "baseline" else "hybrid + reranker"
        false_matches = [row["id"] for row in negatives if row[mode]]
        timings = [row[mode]["latency_ms"] for row in rows]
        lines.append(f"| {label} | {fmt(len(false_matches) / len(negatives))} | "
                     f"{', '.join(false_matches) if false_matches else 'none'} | "
                     f"{statistics.median(timings):.2f} | {percentile(timings, 0.95):.2f} |")
    lines += [
        "",
        "Latency is one sequential local pass excluding model loading, indexing and generation; "
        "not a production benchmark. False-match rate is the fraction of questions with no "
        "complete answer in the corpus that return any passage; some may have related context. "
        "Bootstrap uncertainty and benchmark construction limitations "
        "remain as described above; these are synthetic development sets, not independent holdouts.",
        "",
        "| Regression query | Metric(s) | Relevant | BM25 top 3 | Hybrid top 3 |",
        "|---|---|---|---|---|",
    ]
    regressions = [row for row in rows if any(row["enhanced"][m] < row["baseline"][m]
                                              for m in ("hit@1", "recall@3"))]
    if regressions:
        for row in regressions:
            metrics = ", ".join(m for m in ("hit@1", "recall@3") if row["enhanced"][m] < row["baseline"][m])
            lines.append(f"| {row['id']} | {metrics} | {', '.join(row['relevant'])} | "
                         f"{', '.join(row['baseline']['retrieved'])} | {', '.join(row['enhanced']['retrieved'])} |")
    else:
        lines.append("| None | — | — | — | — |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    documents, queries = load_data()
    negatives = json.loads(OUT_OF_SCOPE.read_text(encoding="utf-8"))
    if not negatives or len({query["id"] for query in negatives}) != len(negatives):
        raise ValueError("Out-of-scope queries must have unique IDs and cannot be empty")
    if any(not query["query"].strip() for query in negatives):
        raise ValueError("Out-of-scope queries cannot be empty")
    rows, negative_rows = evaluate(documents, queries, negatives, args.min_score)
    result = render(rows, negative_rows, args.min_score, args.bootstrap_samples)
    print(result)
    if not args.no_report:
        if not REPORT.exists():
            raise FileNotFoundError(f"Kick-off report not found: {REPORT}")
        with REPORT.open("a", encoding="utf-8") as report:
            report.write("\n" + result)


if __name__ == "__main__":
    main()
