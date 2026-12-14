# Application security policy assistant: evaluation report

## Context and business goal

This standalone demo helps developers find passages about application security
policies and generates an answer grounded in the retrieved text. The supplied
project contained no organizational policy corpus; all policies are **fictional
examples**, not actual company policy, compliance advice, or a security control.
Do not use the example's requirements or generated answers to make real
security or compliance decisions. Obtain authoritative, approved, current
policies and review answers with their owners before any real use.

The assumed business goal is to help developers locate relevant policy
requirements while avoiding unsupported or misleading statements. Retrieval
quality is valuable because an omitted or irrelevant passage can lead to
incorrect security guidance. Actual policy compliance, generated answer
accuracy, groundedness, policy currency, security outcomes and user satisfaction
are not evaluated.

## Stack and flow

| Layer | Technology | Role |
|---|---|---|
| Application | Python | Application, retrieval, generation and evaluation |
| UI | Streamlit | Questions, generated answers, source passages and fictional-policy warning |
| Keyword search | BM25 | Lexical baseline and enhanced search with security-domain synonyms and typo correction |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Encodes policy passages and questions |
| Vector index | ChromaDB | Ephemeral in-memory cosine search, rebuilt at startup |
| Fusion | Reciprocal rank fusion | Combines BM25 and vector candidates |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Scores candidates and applies a provisional -8.0 logit cutoff |
| LLM | Local OpenAI-compatible API, default Ollama `llama3.2` | Generates an answer from retrieved passages |
| Testing | pytest | Unit and component tests |
| Version control | Git / GitHub | Intended source hosting; this directory is not currently a Git repository |

Enhanced BM25 and vector search independently retrieve candidates. The app
fuses their rankings, reranks up to 12 passages with the cross-encoder, and
provides up to three passages above the cutoff to the local LLM. If none pass,
the app reports no match. The model is instructed to cite passages and avoid
inventing policy details, but neither answer correctness nor citation validity
is automatically verified. The cutoff is an uncalibrated score, not a probability
or a guarantee that a passage answers a question.

## Measurement design

**Primary metric: Hit@1**, the fraction of answerable questions whose first
retrieved passage is labeled relevant. **Secondary: Recall@3**, the fraction
of relevant passages retrieved in the top three, averaged across questions.
Each question currently has one labeled passage, so Recall@3 is also the
fraction with that passage in the top three. Fewer than three or zero results
are scored as returned.

We also measure out-of-scope **false-match rate**: the proportion of questions
with no passage that fully answers them for which the retriever returns anything.
This is deliberately strict; relevant background context can still be returned
for an unanswerable question. Retrieval cannot reliably determine if an answer
is complete. Search latency is reported as a descriptive guardrail.

The synthetic development set has 12 example policies, 36 labeled questions
(12 each using standard wording, alternative terminology, or misspellings),
and 15 out-of-scope questions, including missing policy specifics. The
development set and terminology map were written together and are not an
independently labeled holdout. The test mix does not represent actual traffic.

The evaluator compares baseline BM25 with hybrid retrieval on identical inputs
and measures paired relative changes. It uses 10,000 paired, topic-cluster
bootstrap samples with seed 20261214; variants of the same policy are resampled
together. The target is a 30% relative Hit@1 increase over the baseline, with
the 95% relative bootstrap lower bound exceeding 30%. This interval describes
sampling on the synthetic development set, not population uncertainty or
adjustment for tuning. An observed gain cannot establish production performance.
Search latency is one sequential local pass excluding model loading, indexing,
and LLM generation, not an end-to-end capacity benchmark.

## Reproduce

See [README.md](README.md) for installation, model downloads, and starting the
local server and UI. From the project root:

```sh
python -m pytest -q
python -m scripts.evaluate_hybrid
```

The evaluation does not call the LLM. It appends timestamped metrics and input
hashes to this report. Use `--no-report` to avoid changing the file. The
lexical-only comparison is `python -m scripts.evaluate`. Model revisions and
dependencies are not pinned, so environment changes may affect results.

## Measurement history

### Iteration 1: policy-domain retrieval

The previous support-corpus threshold and approach were reused without
policy-domain calibration. On the first policy measurements, baseline BM25
achieved Hit@1 69.44% and Recall@3 83.33%. The hybrid reached 100% on both
metrics, a **44% relative Hit@1 increase**; its paired 95% relative interval
was **24.14%–71.43%**. The point estimate exceeds 30%, but the lower bound is
below the predeclared 30% target: the desired improvement above benchmark
sampling variability is **not established**. Enhanced lexical-only BM25 also
reached 100% on both metrics, so the hybrid models are not demonstrated to
improve in-scope retrieval over that simpler method.

The hybrid returned passages for **7 of 15 (46.67%)** unanswerable policy
questions, versus 10 of 15 for baseline BM25. In particular, questions about
unlisted deadlines, approved vendors, incident phone numbers, retention and
specific encryption requirements still retrieved related context. This is a
serious limitation: a relevant-looking passage may not contain the requested
answer. The lexical-only enhanced mode returned passages for 11 of 15. The LLM
is instructed to abstain when the answer is absent, but generated abstentions,
correctness and citations have not been evaluated. The synthetic set was
developed with the terminology map, and there is no independent holdout.

The next step is not to tune the cutoff on these examples; obtain authorized,
independently labeled policy questions with answerability judgments, assess
generated answers and citations, and calibrate a fail-closed answerability
policy on a separate development set before evaluating a frozen holdout.

The first logged policy runs used evaluator wording saying that out-of-scope
queries have "no relevant passage." Some have related passages but no *complete
answer*; the strict false-match definition and the counts remain the same.

## Measurement run — 2026-12-14T12:18:41+00:00

Python 3.13.9; 36 queries; top-k=3; 10,000 paired document-cluster bootstrap replicates, seed 20261214.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `f8af6af4d117cbb4cbb3b8a6eb84f5cb55bd7dceb010e937d3a9ff7f41dc30c3` |
| `data/evaluation.json` | `2b9db290bdff01032b4628a1bee564e858ee776631cc54d78539e13852f48a76` |
| `data/out_of_scope.json` | `800639190221a271b591eb1216c6ca0b7db2b2224bdce337eb396f5c35704008` |
| `rag/retrieval.py` | `8458a01242ede76084dcede69a8dd3ae43ea08f63c17d4b2425ec8e94345bb0d` |
| `scripts/evaluate.py` | `b8103331bcd3687f62e77f68c89067a31a62b573b970c5ffa5709931ef724e16` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| All | 36 | baseline | 69.44% | 83.33% |
| All | 36 | enhanced | 100.00% | 100.00% |
| standard | 12 | baseline | 100.00% | 100.00% |
| standard | 12 | enhanced | 100.00% | 100.00% |
| terminology | 12 | baseline | 33.33% | 58.33% |
| terminology | 12 | enhanced | 100.00% | 100.00% |
| typo | 12 | baseline | 75.00% | 91.67% |
| typo | 12 | enhanced | 100.00% | 100.00% |

| Metric | Absolute change (percentage points) | Relative change | 95% CI absolute (pp) | 95% CI relative |
|---|---:|---:|---:|---:|
| hit@1 | +30.56 | 44.00% | [+19.44, +41.67] | [24.14%, 71.43%] |
| recall@3 | +16.67 | 20.00% | [+8.33, +25.00] | [9.09%, 33.33%] |

Confidence intervals resample relevance-set clusters, keeping paired mode results and query variants together; they quantify sampling uncertainty on this synthetic benchmark, not real-world generalization.

| Mode | Search latency p50 (ms) | Search latency p95 (ms) |
|---|---:|---:|
| baseline | 0.011 | 0.023 |
| enhanced | 0.025 | 0.059 |

Latency is a single sequential local pass per mode (baseline always first), excluding index construction; it is descriptive, not a controlled production benchmark.

| Regression query | Metric(s) | Relevant | Baseline top 3 | Enhanced top 3 |
|---|---|---|---|---|
| None | — | — | — | — |

**Baseline hit@1 misses (11):** p01, p02, p03, p08, p09, p10, p11, p12, t03, t04, t08.

**Baseline recall@3 misses (6):** p01, p08, p09, p10, p11, t03.

**Enhanced hit@1 misses (0):** none.

**Enhanced recall@3 misses (0):** none.

### Out-of-scope queries

These synthetic queries have no relevant passage. False-match rate is the fraction for which the retriever returned at least one passage; lower is better. This set was designed alongside the fix and is not an independent holdout.

| Mode | Queries | No matches | False-match rate | False-match IDs |
|---|---:|---:|---:|---|
| baseline | 15 | 5 | 66.67% | o03, o05, o06, o07, o08, o09, o10, o11, o14, o15 |
| enhanced | 15 | 4 | 73.33% | o03, o05, o06, o07, o08, o09, o10, o11, o13, o14, o15 |

## Hybrid measurement run — 2026-12-14T12:18:53+00:00

Python 3.13.9; 36 in-scope and 15 out-of-scope queries; top-k=3; 10,000 paired topic-cluster bootstrap replicates, seed 20261214.

Embedding: `sentence-transformers/all-MiniLM-L6-v2`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; cross-encoder minimum logit: -8.00; candidate limit: 12. Baseline is current BM25 with stop-word filtering; hybrid combines enhanced BM25 and vector retrieval using reciprocal rank fusion, then reranks and filters.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `f8af6af4d117cbb4cbb3b8a6eb84f5cb55bd7dceb010e937d3a9ff7f41dc30c3` |
| `data/evaluation.json` | `2b9db290bdff01032b4628a1bee564e858ee776631cc54d78539e13852f48a76` |
| `data/out_of_scope.json` | `800639190221a271b591eb1216c6ca0b7db2b2224bdce337eb396f5c35704008` |
| `rag/retrieval.py` | `8458a01242ede76084dcede69a8dd3ae43ea08f63c17d4b2425ec8e94345bb0d` |
| `rag/hybrid.py` | `5ce4a2621787330a8a9ebc11e27a9a971d1f313e67862f54d5231dd4932bf080` |
| `scripts/evaluate.py` | `b8103331bcd3687f62e77f68c89067a31a62b573b970c5ffa5709931ef724e16` |
| `scripts/evaluate_hybrid.py` | `f993bb82f819a19b66998fcd5fdbfd273959117ef6c800777969c2197292b1c6` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| all | 36 | BM25 | 69.44% | 83.33% |
| all | 36 | hybrid + reranker | 100.00% | 100.00% |
| standard | 12 | BM25 | 100.00% | 100.00% |
| standard | 12 | hybrid + reranker | 100.00% | 100.00% |
| terminology | 12 | BM25 | 33.33% | 58.33% |
| terminology | 12 | hybrid + reranker | 100.00% | 100.00% |
| typo | 12 | BM25 | 75.00% | 91.67% |
| typo | 12 | hybrid + reranker | 100.00% | 100.00% |

| Metric | Absolute change (pp) | Relative change | 95% relative CI |
|---|---:|---:|---:|
| hit@1 | +30.56 | 44.00% | [24.14%, 71.43%] |
| recall@3 | +16.67 | 20.00% | [9.09%, 33.33%] |

| Mode | Out-of-scope false-match rate | False-match IDs | p50 latency (ms) | p95 latency (ms) |
|---|---:|---|---:|---:|
| BM25 | 66.67% | o03, o05, o06, o07, o08, o09, o10, o11, o14, o15 | 0.01 | 0.03 |
| hybrid + reranker | 46.67% | o05, o06, o07, o08, o09, o10, o14 | 13.96 | 137.22 |

Latency is one sequential local pass excluding model loading, indexing and generation; not a production benchmark. False-match rate is the fraction of unanswerable queries returning any passage. Bootstrap uncertainty and benchmark construction limitations remain as described above; these are synthetic development sets, not independent holdouts.

| Regression query | Metric(s) | Relevant | BM25 top 3 | Hybrid top 3 |
|---|---|---|---|---|
| None | — | — | — | — |

## Hybrid measurement run — 2026-12-14T12:19:28+00:00

Python 3.13.9; 36 in-scope and 15 out-of-scope queries; top-k=3; 10,000 paired topic-cluster bootstrap replicates, seed 20261214.

Embedding: `sentence-transformers/all-MiniLM-L6-v2`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; cross-encoder minimum logit: -8.00; candidate limit: 12. Baseline is current BM25 with stop-word filtering; hybrid combines enhanced BM25 and vector retrieval using reciprocal rank fusion, then reranks and filters.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `f8af6af4d117cbb4cbb3b8a6eb84f5cb55bd7dceb010e937d3a9ff7f41dc30c3` |
| `data/evaluation.json` | `2b9db290bdff01032b4628a1bee564e858ee776631cc54d78539e13852f48a76` |
| `data/out_of_scope.json` | `800639190221a271b591eb1216c6ca0b7db2b2224bdce337eb396f5c35704008` |
| `rag/retrieval.py` | `8458a01242ede76084dcede69a8dd3ae43ea08f63c17d4b2425ec8e94345bb0d` |
| `rag/hybrid.py` | `5ce4a2621787330a8a9ebc11e27a9a971d1f313e67862f54d5231dd4932bf080` |
| `scripts/evaluate.py` | `ce22097ad288d07614d414d9365487793f8d44370c1533be154e9c0c59441125` |
| `scripts/evaluate_hybrid.py` | `648b5e1c69364f00ea156139bfe81d0f6aa5e3e8d87b9447844df913e49d195a` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| all | 36 | BM25 | 69.44% | 83.33% |
| all | 36 | hybrid + reranker | 100.00% | 100.00% |
| standard | 12 | BM25 | 100.00% | 100.00% |
| standard | 12 | hybrid + reranker | 100.00% | 100.00% |
| terminology | 12 | BM25 | 33.33% | 58.33% |
| terminology | 12 | hybrid + reranker | 100.00% | 100.00% |
| typo | 12 | BM25 | 75.00% | 91.67% |
| typo | 12 | hybrid + reranker | 100.00% | 100.00% |

| Metric | Absolute change (pp) | Relative change | 95% relative CI |
|---|---:|---:|---:|
| hit@1 | +30.56 | 44.00% | [24.14%, 71.43%] |
| recall@3 | +16.67 | 20.00% | [9.09%, 33.33%] |

| Mode | Out-of-scope false-match rate | False-match IDs | p50 latency (ms) | p95 latency (ms) |
|---|---:|---|---:|---:|
| BM25 | 66.67% | o03, o05, o06, o07, o08, o09, o10, o11, o14, o15 | 0.02 | 0.04 |
| hybrid + reranker | 46.67% | o05, o06, o07, o08, o09, o10, o14 | 14.98 | 221.13 |

Latency is one sequential local pass excluding model loading, indexing and generation; not a production benchmark. False-match rate is the fraction of questions with no complete answer in the corpus that return any passage; some may have related context. Bootstrap uncertainty and benchmark construction limitations remain as described above; these are synthetic development sets, not independent holdouts.

| Regression query | Metric(s) | Relevant | BM25 top 3 | Hybrid top 3 |
|---|---|---|---|---|
| None | — | — | — | — |

## Hybrid measurement run — 2026-12-14T12:49:42+00:00

Python 3.13.9; 36 in-scope and 15 out-of-scope queries; top-k=3; 10,000 paired topic-cluster bootstrap replicates, seed 20261214.

Embedding: `sentence-transformers/all-MiniLM-L6-v2`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; cross-encoder minimum logit: -8.00; candidate limit: 12. Baseline is current BM25 with stop-word filtering; hybrid combines enhanced BM25 and vector retrieval using reciprocal rank fusion, then reranks and filters.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `f8af6af4d117cbb4cbb3b8a6eb84f5cb55bd7dceb010e937d3a9ff7f41dc30c3` |
| `data/evaluation.json` | `2b9db290bdff01032b4628a1bee564e858ee776631cc54d78539e13852f48a76` |
| `data/out_of_scope.json` | `800639190221a271b591eb1216c6ca0b7db2b2224bdce337eb396f5c35704008` |
| `rag/retrieval.py` | `8458a01242ede76084dcede69a8dd3ae43ea08f63c17d4b2425ec8e94345bb0d` |
| `rag/hybrid.py` | `5ce4a2621787330a8a9ebc11e27a9a971d1f313e67862f54d5231dd4932bf080` |
| `scripts/evaluate.py` | `ce22097ad288d07614d414d9365487793f8d44370c1533be154e9c0c59441125` |
| `scripts/evaluate_hybrid.py` | `648b5e1c69364f00ea156139bfe81d0f6aa5e3e8d87b9447844df913e49d195a` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| all | 36 | BM25 | 69.44% | 83.33% |
| all | 36 | hybrid + reranker | 100.00% | 100.00% |
| standard | 12 | BM25 | 100.00% | 100.00% |
| standard | 12 | hybrid + reranker | 100.00% | 100.00% |
| terminology | 12 | BM25 | 33.33% | 58.33% |
| terminology | 12 | hybrid + reranker | 100.00% | 100.00% |
| typo | 12 | BM25 | 75.00% | 91.67% |
| typo | 12 | hybrid + reranker | 100.00% | 100.00% |

| Metric | Absolute change (pp) | Relative change | 95% relative CI |
|---|---:|---:|---:|
| hit@1 | +30.56 | 44.00% | [24.14%, 71.43%] |
| recall@3 | +16.67 | 20.00% | [9.09%, 33.33%] |

| Mode | Out-of-scope false-match rate | False-match IDs | p50 latency (ms) | p95 latency (ms) |
|---|---:|---|---:|---:|
| BM25 | 66.67% | o03, o05, o06, o07, o08, o09, o10, o11, o14, o15 | 0.01 | 0.02 |
| hybrid + reranker | 46.67% | o05, o06, o07, o08, o09, o10, o14 | 13.83 | 17.10 |

Latency is one sequential local pass excluding model loading, indexing and generation; not a production benchmark. False-match rate is the fraction of questions with no complete answer in the corpus that return any passage; some may have related context. Bootstrap uncertainty and benchmark construction limitations remain as described above; these are synthetic development sets, not independent holdouts.

| Regression query | Metric(s) | Relevant | BM25 top 3 | Hybrid top 3 |
|---|---|---|---|---|
| None | — | — | — | — |

## Hybrid measurement run — 2026-12-14T16:49:32+00:00

Python 3.13.9; 36 in-scope and 15 out-of-scope queries; top-k=3; 10,000 paired topic-cluster bootstrap replicates, seed 20261214.

Embedding: `sentence-transformers/all-MiniLM-L6-v2`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; cross-encoder minimum logit: -8.00; candidate limit: 12. Baseline is current BM25 with stop-word filtering; hybrid combines enhanced BM25 and vector retrieval using reciprocal rank fusion, then reranks and filters.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `f8af6af4d117cbb4cbb3b8a6eb84f5cb55bd7dceb010e937d3a9ff7f41dc30c3` |
| `data/evaluation.json` | `2b9db290bdff01032b4628a1bee564e858ee776631cc54d78539e13852f48a76` |
| `data/out_of_scope.json` | `800639190221a271b591eb1216c6ca0b7db2b2224bdce337eb396f5c35704008` |
| `rag/retrieval.py` | `8458a01242ede76084dcede69a8dd3ae43ea08f63c17d4b2425ec8e94345bb0d` |
| `rag/hybrid.py` | `5ce4a2621787330a8a9ebc11e27a9a971d1f313e67862f54d5231dd4932bf080` |
| `scripts/evaluate.py` | `ce22097ad288d07614d414d9365487793f8d44370c1533be154e9c0c59441125` |
| `scripts/evaluate_hybrid.py` | `648b5e1c69364f00ea156139bfe81d0f6aa5e3e8d87b9447844df913e49d195a` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| all | 36 | BM25 | 69.44% | 83.33% |
| all | 36 | hybrid + reranker | 100.00% | 100.00% |
| standard | 12 | BM25 | 100.00% | 100.00% |
| standard | 12 | hybrid + reranker | 100.00% | 100.00% |
| terminology | 12 | BM25 | 33.33% | 58.33% |
| terminology | 12 | hybrid + reranker | 100.00% | 100.00% |
| typo | 12 | BM25 | 75.00% | 91.67% |
| typo | 12 | hybrid + reranker | 100.00% | 100.00% |

| Metric | Absolute change (pp) | Relative change | 95% relative CI |
|---|---:|---:|---:|
| hit@1 | +30.56 | 44.00% | [24.14%, 71.43%] |
| recall@3 | +16.67 | 20.00% | [9.09%, 33.33%] |

| Mode | Out-of-scope false-match rate | False-match IDs | p50 latency (ms) | p95 latency (ms) |
|---|---:|---|---:|---:|
| BM25 | 66.67% | o03, o05, o06, o07, o08, o09, o10, o11, o14, o15 | 0.01 | 0.02 |
| hybrid + reranker | 46.67% | o05, o06, o07, o08, o09, o10, o14 | 13.92 | 17.68 |

Latency is one sequential local pass excluding model loading, indexing and generation; not a production benchmark. False-match rate is the fraction of questions with no complete answer in the corpus that return any passage; some may have related context. Bootstrap uncertainty and benchmark construction limitations remain as described above; these are synthetic development sets, not independent holdouts.

| Regression query | Metric(s) | Relevant | BM25 top 3 | Hybrid top 3 |
|---|---|---|---|---|
| None | — | — | — | — |
