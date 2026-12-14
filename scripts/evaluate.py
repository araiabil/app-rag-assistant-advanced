"""Compare retrieval modes on the same labeled queries and append a report."""

import argparse
import hashlib
import json
import platform
import random
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from rag.retrieval import Retriever


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "data" / "documents.json"
QUERIES = ROOT / "data" / "evaluation.json"
OUT_OF_SCOPE = ROOT / "data" / "out_of_scope.json"
REPORT = ROOT / "RAG_REPORT.md"
SEED = 20261214
K = 3


def load_data():
    documents = json.loads(DOCUMENTS.read_text(encoding="utf-8"))
    queries = json.loads(QUERIES.read_text(encoding="utf-8"))
    document_ids = [doc["id"] for doc in documents]
    query_ids = [query["id"] for query in queries]
    if not documents or len(set(document_ids)) != len(document_ids):
        raise ValueError("Documents must have unique IDs and cannot be empty")
    if not queries or len(set(query_ids)) != len(query_ids):
        raise ValueError("Queries must have unique IDs and cannot be empty")
    for query in queries:
        relevant = query["relevant"]
        if not query["query"].strip() or not query["condition"].strip():
            raise ValueError(f"Empty query or condition: {query['id']}")
        if not relevant or len(set(relevant)) != len(relevant) or not set(relevant) <= set(document_ids):
            raise ValueError(f"Invalid relevance labels: {query['id']}")
    return documents, queries


def score_query(relevant, hits):
    """Return top-1 hit and recall@3; a short/empty result is never padded."""
    relevant = set(relevant)
    ranked = [hit.document_id for hit in hits]
    return {
        "hit@1": float(bool(ranked) and ranked[0] in relevant),
        "recall@3": len(relevant.intersection(ranked[:K])) / len(relevant),
    }


def evaluate(documents, queries):
    retrievers = {mode: Retriever(documents, mode) for mode in ("baseline", "enhanced")}
    rows = []
    for query in queries:
        row = {"id": query["id"], "condition": query["condition"], "relevant": query["relevant"]}
        for mode, retriever in retrievers.items():
            start = time.perf_counter_ns()
            hits = retriever.search(query["query"], K)
            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
            row[mode] = {
                **score_query(query["relevant"], hits),
                "retrieved": [hit.document_id for hit in hits],
                "latency_ms": elapsed_ms,
            }
        rows.append(row)
    return rows


def mean(rows, mode, metric):
    return statistics.fmean(row[mode][metric] for row in rows)


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def bootstrap(rows, metric, samples=10000, seed=SEED):
    """Paired, document-cluster bootstrap to account for variants of one topic."""
    if samples < 1:
        raise ValueError("Bootstrap samples must be positive")
    clusters = defaultdict(list)
    for row in rows:
        # Queries with the same relevance set are related variants.
        clusters[tuple(sorted(row["relevant"]))].append(row)
    groups = list(clusters.values())
    rng = random.Random(seed)
    differences, relatives = [], []
    for _ in range(samples):
        sampled = [row for _ in groups for row in rng.choice(groups)]
        baseline = mean(sampled, "baseline", metric)
        enhanced = mean(sampled, "enhanced", metric)
        differences.append(enhanced - baseline)
        if baseline > 0:
            relatives.append((enhanced - baseline) / baseline)
    return {
        "difference": (percentile(differences, 0.025), percentile(differences, 0.975)),
        "relative": (percentile(relatives, 0.025), percentile(relatives, 0.975))
        if len(relatives) == samples else None,
        "clusters": len(groups),
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value):
    return f"{value * 100:.2f}%"


def evaluate_out_of_scope(documents, queries):
    if not queries or len({query["id"] for query in queries}) != len(queries):
        raise ValueError("Out-of-scope queries must have unique IDs and cannot be empty")
    if any(not query["query"].strip() for query in queries):
        raise ValueError("Out-of-scope queries cannot be empty")
    retrievers = {mode: Retriever(documents, mode) for mode in ("baseline", "enhanced")}
    return [
        {
            "id": query["id"],
            **{mode: [hit.document_id for hit in retriever.search(query["query"], K)]
               for mode, retriever in retrievers.items()},
        }
        for query in queries
    ]


def render(rows, samples, out_of_scope):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        f"## Measurement run — {now}",
        "",
        f"Python {platform.python_version()}; {len(rows)} queries; top-k={K}; "
        f"{samples:,} paired document-cluster bootstrap replicates, seed {SEED}.",
        "",
        "| Input | SHA-256 |",
        "|---|---|",
    ]
    for path in (DOCUMENTS, QUERIES, OUT_OF_SCOPE, ROOT / "rag" / "retrieval.py", Path(__file__)):
        lines.append(f"| `{path.relative_to(ROOT)}` | `{sha256(path)}` |")
    lines.extend(["", "| Condition | n | Mode | Hit@1 | Recall@3 |",
                  "|---|---:|---|---:|---:|"])
    conditions = [("All", rows)] + [
        (condition, [row for row in rows if row["condition"] == condition])
        for condition in sorted({row["condition"] for row in rows})
    ]
    for condition, subset in conditions:
        for mode in ("baseline", "enhanced"):
            lines.append(
                f"| {condition} | {len(subset)} | {mode} | "
                f"{fmt(mean(subset, mode, 'hit@1'))} | {fmt(mean(subset, mode, 'recall@3'))} |"
            )
    lines.extend(["", "| Metric | Absolute change (percentage points) | Relative change | "
                  "95% CI absolute (pp) | 95% CI relative |",
                  "|---|---:|---:|---:|---:|"])
    for metric in ("hit@1", "recall@3"):
        baseline = mean(rows, "baseline", metric)
        enhanced = mean(rows, "enhanced", metric)
        interval = bootstrap(rows, metric, samples)
        absolute_ci = interval["difference"]
        relative_ci = interval["relative"]
        relative = fmt((enhanced - baseline) / baseline) if baseline else "undefined"
        relative_range = (
            f"[{fmt(relative_ci[0])}, {fmt(relative_ci[1])}]" if relative_ci else "undefined"
        )
        lines.append(
            f"| {metric} | {(enhanced - baseline) * 100:+.2f} | {relative} | "
            f"[{absolute_ci[0] * 100:+.2f}, {absolute_ci[1] * 100:+.2f}] | {relative_range} |"
        )
    lines.extend([
        "",
        "Confidence intervals resample relevance-set clusters, keeping paired mode results and "
        "query variants together; they quantify sampling uncertainty on this synthetic benchmark, "
        "not real-world generalization.",
        "",
        "| Mode | Search latency p50 (ms) | Search latency p95 (ms) |",
        "|---|---:|---:|",
    ])
    for mode in ("baseline", "enhanced"):
        times = [row[mode]["latency_ms"] for row in rows]
        lines.append(f"| {mode} | {percentile(times, 0.5):.3f} | {percentile(times, 0.95):.3f} |")
    lines.extend([
        "",
        "Latency is a single sequential local pass per mode (baseline always first), excluding "
        "index construction; it is descriptive, not a controlled production benchmark.",
        "",
        "| Regression query | Metric(s) | Relevant | Baseline top 3 | Enhanced top 3 |",
        "|---|---|---|---|---|",
    ])
    metrics = ("hit@1", "recall@3")
    regressions = [row for row in rows if any(row["enhanced"][m] < row["baseline"][m] for m in metrics)]
    if regressions:
        for row in regressions:
            worsened = ", ".join(metric for metric in metrics if row["enhanced"][metric] < row["baseline"][metric])
            lines.append(
                f"| {row['id']} | {worsened} | {', '.join(row['relevant'])} | "
                f"{', '.join(row['baseline']['retrieved'])} | {', '.join(row['enhanced']['retrieved'])} |"
            )
    else:
        lines.append("| None | — | — | — | — |")
    for mode in ("baseline", "enhanced"):
        for metric in metrics:
            misses = [row["id"] for row in rows if row[mode][metric] < 1]
            lines.extend(["", f"**{mode.capitalize()} {metric} misses ({len(misses)}):** "
                          + (", ".join(misses) if misses else "none") + "."])
    lines.extend([
        "",
        "### Out-of-scope queries",
        "",
        "These synthetic queries have no passage containing a complete answer. False-match rate is the fraction "
        "for which the retriever returned at least one passage; lower is better. "
        "This set was designed alongside the fix and is not an independent holdout.",
        "",
        "| Mode | Queries | No matches | False-match rate | False-match IDs |",
        "|---|---:|---:|---:|---|",
    ])
    for mode in ("baseline", "enhanced"):
        false_matches = [row["id"] for row in out_of_scope if row[mode]]
        lines.append(
            f"| {mode} | {len(out_of_scope)} | {len(out_of_scope) - len(false_matches)} | "
            f"{fmt(len(false_matches) / len(out_of_scope))} | "
            f"{', '.join(false_matches) if false_matches else 'none'} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--no-report", action="store_true", help="Print results without changing the report")
    args = parser.parse_args()
    documents, queries = load_data()
    rows = evaluate(documents, queries)
    out_of_scope_queries = json.loads(OUT_OF_SCOPE.read_text(encoding="utf-8"))
    out_of_scope = evaluate_out_of_scope(documents, out_of_scope_queries)
    result = render(rows, args.bootstrap_samples, out_of_scope)
    print(result)
    if not args.no_report:
        if not REPORT.exists():
            raise FileNotFoundError(f"Kick-off report not found: {REPORT}")
        with REPORT.open("a", encoding="utf-8") as report:
            report.write("\n" + result)
        print(f"Appended measurement to {REPORT}")


if __name__ == "__main__":
    main()
