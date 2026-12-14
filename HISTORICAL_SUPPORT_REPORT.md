# Historical report: synthetic customer-support dataset

This report documents the previous customer-support demonstration. Its corpus
and queries have since been replaced with fictional application-security
policies; the historic hashes and results do not describe the current dataset.

## Context and scope

The initial directory contained no application, documents, or production
telemetry. At the user's direction, this project is a **standalone synthetic
customer-support assistant**, not an improvement measured on an existing
production system. The assumed goal is to help users resolve support questions
accurately and reduce avoidable support contacts. The current application
retrieves support passages and sends them to a local language model to generate
an answer; the automated experiments measure **retrieval only**.

The corpus contains 24 short, artificial support passages, each used as a single
pre-chunked document. Missing a relevant passage can leave a generated answer
unsupported or incomplete, while irrelevant passages can mislead the model.
Actual support resolution, user satisfaction, answer faithfulness and correctness,
security, freshness, cost, and end-to-end latency remain unmeasured.

## Technology stack and request flow

| Layer | Technology | Role |
|---|---|---|
| Application | Python | Retrieval, generation, evaluation, and application logic |
| Interface | Streamlit | Accepts questions and displays answers and retrieved sources |
| Keyword search | In-memory BM25 | Scores exact terms; enhanced mode also expands domain synonyms and corrects some typos |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Encodes passages and queries as normalized vectors |
| Vector database | ChromaDB | Stores vectors in an ephemeral, in-memory collection and retrieves cosine-similar passages |
| Fusion | Reciprocal rank fusion | Combines keyword and vector candidate rankings |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Scores query–passage pairs and filters candidates using a provisional threshold |
| Answer generation | Local OpenAI-compatible API, default Ollama `llama3.2` | Generates an answer from the question and retrieved passages |
| Testing | pytest | Exercises retrieval, generation integration with mocks, and CLI behavior |
| Version control | Git / GitHub | Intended for source control and hosting; the supplied directory was not a Git repository |

At startup, the app reads `data/documents.json`, embeds the passages, and builds
the in-memory Chroma collection. For a question, enhanced BM25 and vector search
each retrieve candidates; reciprocal rank fusion selects up to 12 combined
candidates. A cross-encoder reranks them using the original query plus domain
expansions. Up to three passages scoring at least **-8.0** are displayed and sent
with the question to the local LLM. If none pass, the interface reports no
match and does not call the LLM. The cutoff is an uncalibrated model logit,
not a probability or a guarantee of answerability. The generation prompt asks
the model to use and cite the supplied passages, but the application does not
verify citations or prevent hallucinations.

Chroma is rebuilt on restart rather than persisted. Embedding and reranker model
weights are downloaded on first use and cached locally. The configured LLM URL
is restricted to a local host; see [README.md](README.md) for setup and model
configuration.

## Measurement design

The chosen retrieval metrics reflect the need to put supporting evidence in
front of the generator:

| Metric | Definition | Desired direction |
|---|---|---|
| **Hit@1** (primary) | Fraction of questions whose first passage is labeled relevant | Higher |
| **Recall@3** (secondary) | Fraction of labeled relevant passages in the top three, averaged per question | Higher |
| Out-of-scope false-match rate (guardrail) | Fraction of unanswerable questions returning at least one passage | Lower |
| Search latency p50 / p95 (guardrail) | Median and 95th-percentile local search time in the recorded run | Lower |

With one relevant passage per question, Recall@3 is also the fraction with
the right passage anywhere in the top three. Empty or short result lists are
scored as returned. A relevant retrieved passage is **not** necessarily a
correct generated answer. The target is at least a **30% relative increase**
in Hit@1 over baseline, with the lower bound of the paired 95% bootstrap
interval above 30% on the benchmark.

The in-scope benchmark (`data/evaluation.json`) has 72 manually labeled
questions: 24 each with standard wording, alternative terminology, or typos.
Each question has one relevant passage among the 24 candidates in
`data/documents.json`. The separate `data/out_of_scope.json` has 15 questions
with no relevant passage. The equal-weight condition mix is a stress test, not
an estimate of real traffic; labels have not been independently adjudicated.

The final hybrid evaluator compares the **current BM25 baseline**, including
stop-word filtering but without query expansion, to the **hybrid app retriever**
on the same passages and questions. It reports per-condition results,
regressions, out-of-scope false matches, and one sequential pass of search
latency excluding model loading, indexing, and LLM generation. It uses 10,000
paired bootstrap samples of the 24 relevance-set clusters, keeping variants
of each topic together; seed `20261214` is fixed. Relative change is
`(hybrid - baseline) / baseline`, not percentage-point change. The lexical
evaluator separately compares baseline with synonym- and typo-enhanced BM25.

**Validity limitation:** the corpus, questions, relevance labels, terminology
map, and out-of-scope examples were developed together, and the hybrid threshold
was selected using these same data. The bootstrap describes resampling of these
synthetic topics, not production uncertainty or selection bias. There is no
independently labeled holdout or answer-quality evaluation, and model revisions
and dependency versions are not pinned. Results must not be presented as a
validated production improvement.

## Results and decisions

| Configuration | Hit@1 | Recall@3 | Out-of-scope false matches | Interpretation |
|---|---:|---:|---:|---|
| Current BM25 baseline | 63.89% | 73.61% | 4/15 (26.67%) | Literal matching misses terminology and typos |
| Enhanced BM25 | 98.61% | 100.00% | 4/15 (26.67%) | Stronger simple lexical comparator |
| Hybrid + reranker, cutoff -1, original query | 45.83% | 45.83% | 0/15 (0.00%) | Rejected too many valid passages |
| Hybrid + reranker, cutoff -1, expanded query | 61.11% | 61.11% | 0/15 (0.00%) | Query expansion recovered some relevant passages |
| **Current hybrid, cutoff -8, expanded query** | **97.22%** | **97.22%** | **2/15 (13.33%)** | Better retrieval but accepts some unsupported queries |

These are recorded synthetic development-set measurements, not independent
validation. The current hybrid's Hit@1 is **33.33 percentage points** higher
than the current BM25 baseline, or **52.17% relative**; the paired 95% relative
interval is **32.69% to 78.95%**. Thus it exceeds the stated 30% target on
this benchmark only. Recall@3 improves by 32.08% relative, but its relative
interval of 16.95% to 52.17% does not establish a gain above 30%.

The final hybrid run had p50/p95 search times of 13.27/192.62 ms versus
0.01/0.03 ms for BM25; these single-pass local observations are not a capacity
benchmark. Although the requested hybrid stack improves over baseline on these
data, it scores below enhanced BM25 on Hit@1 and Recall@3, so the additional
models have **not** been shown to improve in-scope retrieval over that simpler
alternative. They did yield fewer false matches in this small set. No ablation
isolates the contribution of embeddings or reranking.

The earlier iteration-1 baseline did not remove stop words, so its numbers are
not directly comparable with the current baseline. Each dated run below records
its own conditions, inputs and limitations.

## Reproduce and update

Install the dependencies and local model as described in [README.md](README.md).
The main app and its evaluator require third-party packages and model weights.
From the project root:

```sh
python -m pytest -q
streamlit run app.py --server.address 127.0.0.1
python -m scripts.evaluate_hybrid
```

Run Ollama separately before generating answers. The evaluator does not call
Ollama; it appends a timestamped retrieval comparison and input hashes to this
file. Add `--no-report` to print without appending. Use
`python -m scripts.evaluate` for the lexical-only comparison. Timestamps,
latency, library versions, hardware and model revisions can affect results;
keep inputs, preprocessing and model revisions fixed for meaningful comparisons.

For a stronger next iteration, freeze the selected configuration and evaluate
on independently sourced, representative and independently labeled in-scope
and out-of-scope questions. Compare against enhanced BM25, measure answer
correctness and grounding with human-reviewed references, calibrate abstention,
and assess end-to-end latency and user outcomes before deployment.

## Measurement history

## Measurement run — 2026-12-14T11:08:01+00:00

Python 3.13.9; 72 queries; top-k=3; 10,000 paired document-cluster bootstrap replicates, seed 20261214.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `e01b3e6a896c16e26d8b30f7110f37a4cb89389db2fb1c9475b6317c68a37874` |
| `data/evaluation.json` | `18364c120514684f0ad4801e5e446bd69407dfd520dea437f8369ed361d554cd` |
| `rag/retrieval.py` | `9ee58e62d334d7896337481054f62bc67f7e57b19c73991b7b6a24544401e998` |
| `scripts/evaluate.py` | `0de5bb175708d267b6be19cbc8a0fb44053c08dbb46c9bc44d3f78c2cf1dfa14` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| All | 72 | baseline | 66.67% | 76.39% |
| All | 72 | enhanced | 98.61% | 100.00% |
| standard | 24 | baseline | 100.00% | 100.00% |
| standard | 24 | enhanced | 100.00% | 100.00% |
| terminology | 24 | baseline | 25.00% | 54.17% |
| terminology | 24 | enhanced | 100.00% | 100.00% |
| typo | 24 | baseline | 75.00% | 75.00% |
| typo | 24 | enhanced | 95.83% | 100.00% |

| Metric | Absolute change (percentage points) | Relative change | 95% CI absolute (pp) | 95% CI relative |
|---|---:|---:|---:|---:|
| hit@1 | +31.94 | 47.92% | [+23.61, +41.67] | [30.91%, 71.43%] |
| recall@3 | +23.61 | 30.91% | [+15.28, +31.94] | [18.03%, 46.94%] |

Confidence intervals resample relevance-set clusters, keeping paired mode results and query variants together; they quantify sampling uncertainty on this synthetic benchmark, not real-world generalization.

| Mode | Search latency p50 (ms) | Search latency p95 (ms) |
|---|---:|---:|
| baseline | 0.014 | 0.030 |
| enhanced | 0.035 | 0.145 |

Latency is a single sequential local pass per mode (baseline always first), excluding index construction; it is descriptive, not a controlled production benchmark.

| Regression query | Metric(s) | Relevant | Baseline top 3 | Enhanced top 3 |
|---|---|---|---|---|
| None | — | — | — | — |

**Baseline hit@1 misses (24):** p01, p02, p03, p04, p05, p07, p08, p10, p11, p13, p16, p17, p18, p19, p20, p21, p22, p24, t01, t03, t07, t20, t21, t24.

**Baseline recall@3 misses (17):** p01, p02, p03, p05, p13, p16, p17, p18, p19, p20, p22, t01, t03, t07, t20, t21, t24.

**Enhanced hit@1 misses (1):** t24.

**Enhanced recall@3 misses (0):** none.

### Iteration 1 conclusion

On this synthetic benchmark, Hit@1 increased from 66.67% to 98.61%, a
47.92% relative improvement (31.94 percentage points). The paired
topic-cluster bootstrap's relative 95% interval is 30.91% to 71.43%: its lower
bound narrowly exceeds the chosen 30% threshold. Recall@3 increased from
76.39% to 100.00%, or 30.91% relative; its relative interval, 18.03% to
46.94%, does not establish a 30% gain beyond this benchmark's sampling
variation. No benchmark question regressed on either metric.

The remaining Hit@1 miss, `t24`, retrieves `status` ahead of `limit`: the
four-character typo `limt` is not corrected by the minimum-length rule, while
the unchanged word `check` matches the status passage. The correct passage is
still second. Loosening that rule could increase false corrections; it should
be evaluated on independently labeled short terms before changing it, rather
than tuned to this one question. The local p95 retrieval time rose from
0.030 ms to 0.145 ms in this run; absolute production latency and scaling remain
unmeasured. The acceptance threshold is met **only for this constructed
benchmark**, not demonstrated for a real deployment.

### Iteration 2: unsupported questions

The CLI previously returned unrelated support passages for "what is the capital
of France?" because common words matched the corpus. Both retrieval modes now
exclude common question words before query expansion and scoring, and the CLI
explicitly reports when no passages match. This changes the baseline as well as
the enhanced mode, so iteration 2 numbers are not a direct apples-to-apples
comparison with iteration 1. The original 72-query benchmark is still measured
to expose retrieval regressions. An initial run with only stop-word removal
returned false matches for 6 of 15 out-of-scope examples in enhanced mode:
spelling correction expanded `mount` to `month` and `closest` to `close`.
Restricting corrections to one insertion, deletion, substitution or adjacent
transposition reduced that count to 4 of 15, with no change in enhanced Hit@1
or Recall@3 on the original 72 questions. These synthetic checks were used to
develop the fix, not held out.

The new out-of-scope set includes unrelated subjects and difficult cases sharing
domain words. The filter only prevents matches based entirely on stop words:
meaningful words can overlap across subjects and fuzzy correction can introduce
false matches. It is not a calibrated relevance threshold or a guarantee that a
returned passage answers the question. A production system needs independently
labeled in- and out-of-scope queries, calibrated relevance/answerability checks
and evaluation of false rejection as well as false acceptance.

## Measurement run — 2026-12-14T11:39:50+00:00

Python 3.13.9; 72 queries; top-k=3; 10,000 paired document-cluster bootstrap replicates, seed 20261214.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `e01b3e6a896c16e26d8b30f7110f37a4cb89389db2fb1c9475b6317c68a37874` |
| `data/evaluation.json` | `18364c120514684f0ad4801e5e446bd69407dfd520dea437f8369ed361d554cd` |
| `data/out_of_scope.json` | `9be5dc91211b79bff8fd435194cea43fd57a1c710c6fb0b06b96588a0c9eebf7` |
| `rag/retrieval.py` | `70d85515c18465ef7ecbd22329d2551a349e3bb7716343bd4a5db3a88b9cbe39` |
| `scripts/evaluate.py` | `b8103331bcd3687f62e77f68c89067a31a62b573b970c5ffa5709931ef724e16` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| All | 72 | baseline | 63.89% | 73.61% |
| All | 72 | enhanced | 98.61% | 100.00% |
| standard | 24 | baseline | 100.00% | 100.00% |
| standard | 24 | enhanced | 100.00% | 100.00% |
| terminology | 24 | baseline | 25.00% | 45.83% |
| terminology | 24 | enhanced | 100.00% | 100.00% |
| typo | 24 | baseline | 66.67% | 75.00% |
| typo | 24 | enhanced | 95.83% | 100.00% |

| Metric | Absolute change (percentage points) | Relative change | 95% CI absolute (pp) | 95% CI relative |
|---|---:|---:|---:|---:|
| hit@1 | +34.72 | 54.35% | [+25.00, +44.44] | [33.96%, 82.05%] |
| recall@3 | +26.39 | 35.85% | [+16.67, +36.11] | [20.00%, 56.52%] |

Confidence intervals resample relevance-set clusters, keeping paired mode results and query variants together; they quantify sampling uncertainty on this synthetic benchmark, not real-world generalization.

| Mode | Search latency p50 (ms) | Search latency p95 (ms) |
|---|---:|---:|
| baseline | 0.007 | 0.033 |
| enhanced | 0.013 | 0.069 |

Latency is a single sequential local pass per mode (baseline always first), excluding index construction; it is descriptive, not a controlled production benchmark.

| Regression query | Metric(s) | Relevant | Baseline top 3 | Enhanced top 3 |
|---|---|---|---|---|
| None | — | — | — | — |

**Baseline hit@1 misses (26):** p01, p02, p03, p04, p05, p07, p09, p10, p11, p13, p16, p17, p18, p19, p20, p21, p22, p24, t01, t03, t05, t07, t09, t20, t21, t24.

**Baseline recall@3 misses (19):** p01, p02, p03, p05, p10, p13, p16, p17, p19, p20, p21, p22, p24, t01, t03, t07, t20, t21, t24.

**Enhanced hit@1 misses (1):** t24.

**Enhanced recall@3 misses (0):** none.

### Out-of-scope queries

These synthetic queries have no relevant passage. False-match rate is the fraction for which the retriever returned at least one passage; lower is better. This set was designed alongside the fix and is not an independent holdout.

| Mode | Queries | No matches | False-match rate | False-match IDs |
|---|---:|---:|---:|---|
| baseline | 15 | 11 | 26.67% | o11, o12, o14, o15 |
| enhanced | 15 | 11 | 26.67% | o11, o12, o14, o15 |

## Measurement run — 2026-12-14T11:44:16+00:00

Python 3.13.9; 72 queries; top-k=3; 10,000 paired document-cluster bootstrap replicates, seed 20261214.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `e01b3e6a896c16e26d8b30f7110f37a4cb89389db2fb1c9475b6317c68a37874` |
| `data/evaluation.json` | `18364c120514684f0ad4801e5e446bd69407dfd520dea437f8369ed361d554cd` |
| `data/out_of_scope.json` | `9be5dc91211b79bff8fd435194cea43fd57a1c710c6fb0b06b96588a0c9eebf7` |
| `rag/retrieval.py` | `70d85515c18465ef7ecbd22329d2551a349e3bb7716343bd4a5db3a88b9cbe39` |
| `scripts/evaluate.py` | `b8103331bcd3687f62e77f68c89067a31a62b573b970c5ffa5709931ef724e16` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| All | 72 | baseline | 63.89% | 73.61% |
| All | 72 | enhanced | 98.61% | 100.00% |
| standard | 24 | baseline | 100.00% | 100.00% |
| standard | 24 | enhanced | 100.00% | 100.00% |
| terminology | 24 | baseline | 25.00% | 45.83% |
| terminology | 24 | enhanced | 100.00% | 100.00% |
| typo | 24 | baseline | 66.67% | 75.00% |
| typo | 24 | enhanced | 95.83% | 100.00% |

| Metric | Absolute change (percentage points) | Relative change | 95% CI absolute (pp) | 95% CI relative |
|---|---:|---:|---:|---:|
| hit@1 | +34.72 | 54.35% | [+25.00, +44.44] | [33.96%, 82.05%] |
| recall@3 | +26.39 | 35.85% | [+16.67, +36.11] | [20.00%, 56.52%] |

Confidence intervals resample relevance-set clusters, keeping paired mode results and query variants together; they quantify sampling uncertainty on this synthetic benchmark, not real-world generalization.

| Mode | Search latency p50 (ms) | Search latency p95 (ms) |
|---|---:|---:|
| baseline | 0.006 | 0.009 |
| enhanced | 0.011 | 0.028 |

Latency is a single sequential local pass per mode (baseline always first), excluding index construction; it is descriptive, not a controlled production benchmark.

| Regression query | Metric(s) | Relevant | Baseline top 3 | Enhanced top 3 |
|---|---|---|---|---|
| None | — | — | — | — |

**Baseline hit@1 misses (26):** p01, p02, p03, p04, p05, p07, p09, p10, p11, p13, p16, p17, p18, p19, p20, p21, p22, p24, t01, t03, t05, t07, t09, t20, t21, t24.

**Baseline recall@3 misses (19):** p01, p02, p03, p05, p10, p13, p16, p17, p19, p20, p21, p22, p24, t01, t03, t07, t20, t21, t24.

**Enhanced hit@1 misses (1):** t24.

**Enhanced recall@3 misses (0):** none.

### Out-of-scope queries

These synthetic queries have no relevant passage. False-match rate is the fraction for which the retriever returned at least one passage; lower is better. This set was designed alongside the fix and is not an independent holdout.

| Mode | Queries | No matches | False-match rate | False-match IDs |
|---|---:|---:|---:|---|
| baseline | 15 | 11 | 26.67% | o11, o12, o14, o15 |
| enhanced | 15 | 11 | 26.67% | o11, o12, o14, o15 |

### Iteration 3: hybrid retrieval and reranking

The hybrid app retrieves candidates from enhanced BM25 and a Chroma vector
index, fuses their ranks, and scores the candidates with a cross-encoder.
The first experiment used the original user query and a cross-encoder cutoff
of -1. It rejected many relevant paraphrases: Hit@1 was 45.83%, worse than
BM25's 63.89%, although none of the 15 out-of-scope examples passed.

The next experiment supplied domain expansions to the reranker as well as to
BM25. Hit@1 rose to 61.11%, still below baseline at the same cutoff. A third
experiment lowered the cutoff to -8: Hit@1 rose to 97.22% while two of the
15 out-of-scope examples returned irrelevant passages. The new app uses -8 as
an explicitly provisional tradeoff. This threshold and expansion were chosen
using the same small synthetic evaluation set, so their apparent performance is
optimistic and **not an independent validation**. Scores are uncalibrated logits,
not probabilities; a separate representative holdout is needed to choose a
production threshold. The earlier lexical-only enhanced mode achieved 98.61%
Hit@1 on these questions, so the hybrid stack is not demonstrated to improve
on the simpler enhanced retriever. The new generation step is not evaluated.

The first run below loaded `rag/hybrid.py` before a collection-name-only change,
but its hash was recorded after the file was changed. Thus that one hash does
not identify the exact loaded file; later runs use their recorded files.

## Hybrid measurement run — 2026-12-14T12:01:36+00:00

Python 3.13.9; 72 in-scope and 15 out-of-scope queries; top-k=3; 10,000 paired topic-cluster bootstrap replicates, seed 20261214.

Embedding: `sentence-transformers/all-MiniLM-L6-v2`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; cross-encoder minimum logit: -1.00; candidate limit: 12. Baseline is current BM25 with stop-word filtering; hybrid combines enhanced BM25 and vector retrieval using reciprocal rank fusion, then reranks and filters.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `e01b3e6a896c16e26d8b30f7110f37a4cb89389db2fb1c9475b6317c68a37874` |
| `data/evaluation.json` | `18364c120514684f0ad4801e5e446bd69407dfd520dea437f8369ed361d554cd` |
| `data/out_of_scope.json` | `9be5dc91211b79bff8fd435194cea43fd57a1c710c6fb0b06b96588a0c9eebf7` |
| `rag/retrieval.py` | `70d85515c18465ef7ecbd22329d2551a349e3bb7716343bd4a5db3a88b9cbe39` |
| `rag/hybrid.py` | `5f502278cd90c53f7e5084ff7e88edd201a241742db8cfad71ac3de067e3384f` |
| `scripts/evaluate.py` | `b8103331bcd3687f62e77f68c89067a31a62b573b970c5ffa5709931ef724e16` |
| `scripts/evaluate_hybrid.py` | `f993bb82f819a19b66998fcd5fdbfd273959117ef6c800777969c2197292b1c6` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| all | 72 | BM25 | 63.89% | 73.61% |
| all | 72 | hybrid + reranker | 45.83% | 45.83% |
| standard | 24 | BM25 | 100.00% | 100.00% |
| standard | 24 | hybrid + reranker | 100.00% | 100.00% |
| terminology | 24 | BM25 | 25.00% | 45.83% |
| terminology | 24 | hybrid + reranker | 12.50% | 12.50% |
| typo | 24 | BM25 | 66.67% | 75.00% |
| typo | 24 | hybrid + reranker | 25.00% | 25.00% |

| Metric | Absolute change (pp) | Relative change | 95% relative CI |
|---|---:|---:|---:|
| hit@1 | -18.06 | -28.26% | [-40.38%, -12.50%] |
| recall@3 | -27.78 | -37.74% | [-47.06%, -27.08%] |

| Mode | Out-of-scope false-match rate | False-match IDs | p50 latency (ms) | p95 latency (ms) |
|---|---:|---|---:|---:|
| BM25 | 26.67% | o11, o12, o14, o15 | 0.01 | 0.02 |
| hybrid + reranker | 0.00% | none | 13.27 | 186.97 |

Latency is one sequential local pass excluding model loading, indexing and generation; not a production benchmark. False-match rate is the fraction of unanswerable queries returning any passage. Bootstrap uncertainty and benchmark construction limitations remain as described above; these are synthetic development sets, not independent holdouts.

| Regression query | Metric(s) | Relevant | BM25 top 3 | Hybrid top 3 |
|---|---|---|---|---|
| p04 | recall@3 | payment | time, payment |  |
| p06 | hit@1, recall@3 | cancel | cancel, payment |  |
| p07 | recall@3 | plan | limit, plan |  |
| p11 | recall@3 | privacy | token, reimbursement, privacy |  |
| p12 | hit@1, recall@3 | access | access |  |
| p15 | hit@1, recall@3 | status | status |  |
| p18 | recall@3 | callback | notification, callback, limit |  |
| p23 | hit@1, recall@3 | workspace | workspace, token |  |
| t04 | hit@1, recall@3 | payment | payment, reimbursement |  |
| t06 | hit@1, recall@3 | cancel | cancel, payment |  |
| t08 | hit@1, recall@3 | export | export, import, history |  |
| t09 | recall@3 | import | export, import, history |  |
| t11 | hit@1, recall@3 | privacy | privacy, limit |  |
| t12 | hit@1, recall@3 | access | access |  |
| t13 | hit@1, recall@3 | member | member |  |
| t14 | hit@1, recall@3 | notification | notification |  |
| t15 | hit@1, recall@3 | status | status |  |
| t16 | hit@1, recall@3 | performance | performance |  |
| t17 | hit@1, recall@3 | token | token, callback, workspace |  |
| t19 | hit@1, recall@3 | language | language |  |

## Hybrid measurement run — 2026-12-14T12:02:24+00:00

Python 3.13.9; 72 in-scope and 15 out-of-scope queries; top-k=3; 10,000 paired topic-cluster bootstrap replicates, seed 20261214.

Embedding: `sentence-transformers/all-MiniLM-L6-v2`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; cross-encoder minimum logit: -1.00; candidate limit: 12. Baseline is current BM25 with stop-word filtering; hybrid combines enhanced BM25 and vector retrieval using reciprocal rank fusion, then reranks and filters.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `e01b3e6a896c16e26d8b30f7110f37a4cb89389db2fb1c9475b6317c68a37874` |
| `data/evaluation.json` | `18364c120514684f0ad4801e5e446bd69407dfd520dea437f8369ed361d554cd` |
| `data/out_of_scope.json` | `9be5dc91211b79bff8fd435194cea43fd57a1c710c6fb0b06b96588a0c9eebf7` |
| `rag/retrieval.py` | `70d85515c18465ef7ecbd22329d2551a349e3bb7716343bd4a5db3a88b9cbe39` |
| `rag/hybrid.py` | `a627767759a6e66b6ff56ac5fbb47395629ce2663087e30f56cccc6f3ff84f58` |
| `scripts/evaluate.py` | `b8103331bcd3687f62e77f68c89067a31a62b573b970c5ffa5709931ef724e16` |
| `scripts/evaluate_hybrid.py` | `f993bb82f819a19b66998fcd5fdbfd273959117ef6c800777969c2197292b1c6` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| all | 72 | BM25 | 63.89% | 73.61% |
| all | 72 | hybrid + reranker | 61.11% | 61.11% |
| standard | 24 | BM25 | 100.00% | 100.00% |
| standard | 24 | hybrid + reranker | 100.00% | 100.00% |
| terminology | 24 | BM25 | 25.00% | 45.83% |
| terminology | 24 | hybrid + reranker | 25.00% | 25.00% |
| typo | 24 | BM25 | 66.67% | 75.00% |
| typo | 24 | hybrid + reranker | 58.33% | 58.33% |

| Metric | Absolute change (pp) | Relative change | 95% relative CI |
|---|---:|---:|---:|
| hit@1 | -2.78 | -4.35% | [-19.23%, 14.29%] |
| recall@3 | -12.50 | -16.98% | [-27.78%, -4.35%] |

| Mode | Out-of-scope false-match rate | False-match IDs | p50 latency (ms) | p95 latency (ms) |
|---|---:|---|---:|---:|
| BM25 | 26.67% | o11, o12, o14, o15 | 0.01 | 0.02 |
| hybrid + reranker | 0.00% | none | 13.25 | 14.80 |

Latency is one sequential local pass excluding model loading, indexing and generation; not a production benchmark. False-match rate is the fraction of unanswerable queries returning any passage. Bootstrap uncertainty and benchmark construction limitations remain as described above; these are synthetic development sets, not independent holdouts.

| Regression query | Metric(s) | Relevant | BM25 top 3 | Hybrid top 3 |
|---|---|---|---|---|
| p04 | recall@3 | payment | time, payment |  |
| p06 | hit@1, recall@3 | cancel | cancel, payment |  |
| p07 | recall@3 | plan | limit, plan |  |
| p11 | recall@3 | privacy | token, reimbursement, privacy |  |
| p12 | hit@1, recall@3 | access | access |  |
| p18 | recall@3 | callback | notification, callback, limit |  |
| p23 | hit@1, recall@3 | workspace | workspace, token |  |
| t12 | hit@1, recall@3 | access | access |  |
| t13 | hit@1, recall@3 | member | member |  |
| t15 | hit@1, recall@3 | status | status |  |
| t16 | hit@1, recall@3 | performance | performance |  |
| t17 | hit@1, recall@3 | token | token, callback, workspace |  |

## Hybrid measurement run — 2026-12-14T12:02:40+00:00

Python 3.13.9; 72 in-scope and 15 out-of-scope queries; top-k=3; 10,000 paired topic-cluster bootstrap replicates, seed 20261214.

Embedding: `sentence-transformers/all-MiniLM-L6-v2`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; cross-encoder minimum logit: -8.00; candidate limit: 12. Baseline is current BM25 with stop-word filtering; hybrid combines enhanced BM25 and vector retrieval using reciprocal rank fusion, then reranks and filters.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `e01b3e6a896c16e26d8b30f7110f37a4cb89389db2fb1c9475b6317c68a37874` |
| `data/evaluation.json` | `18364c120514684f0ad4801e5e446bd69407dfd520dea437f8369ed361d554cd` |
| `data/out_of_scope.json` | `9be5dc91211b79bff8fd435194cea43fd57a1c710c6fb0b06b96588a0c9eebf7` |
| `rag/retrieval.py` | `70d85515c18465ef7ecbd22329d2551a349e3bb7716343bd4a5db3a88b9cbe39` |
| `rag/hybrid.py` | `a627767759a6e66b6ff56ac5fbb47395629ce2663087e30f56cccc6f3ff84f58` |
| `scripts/evaluate.py` | `b8103331bcd3687f62e77f68c89067a31a62b573b970c5ffa5709931ef724e16` |
| `scripts/evaluate_hybrid.py` | `f993bb82f819a19b66998fcd5fdbfd273959117ef6c800777969c2197292b1c6` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| all | 72 | BM25 | 63.89% | 73.61% |
| all | 72 | hybrid + reranker | 97.22% | 97.22% |
| standard | 24 | BM25 | 100.00% | 100.00% |
| standard | 24 | hybrid + reranker | 100.00% | 100.00% |
| terminology | 24 | BM25 | 25.00% | 45.83% |
| terminology | 24 | hybrid + reranker | 100.00% | 100.00% |
| typo | 24 | BM25 | 66.67% | 75.00% |
| typo | 24 | hybrid + reranker | 91.67% | 91.67% |

| Metric | Absolute change (pp) | Relative change | 95% relative CI |
|---|---:|---:|---:|
| hit@1 | +33.33 | 52.17% | [32.69%, 78.95%] |
| recall@3 | +23.61 | 32.08% | [16.95%, 52.17%] |

| Mode | Out-of-scope false-match rate | False-match IDs | p50 latency (ms) | p95 latency (ms) |
|---|---:|---|---:|---:|
| BM25 | 26.67% | o11, o12, o14, o15 | 0.01 | 0.02 |
| hybrid + reranker | 13.33% | o12, o15 | 13.24 | 15.00 |

Latency is one sequential local pass excluding model loading, indexing and generation; not a production benchmark. False-match rate is the fraction of unanswerable queries returning any passage. Bootstrap uncertainty and benchmark construction limitations remain as described above; these are synthetic development sets, not independent holdouts.

| Regression query | Metric(s) | Relevant | BM25 top 3 | Hybrid top 3 |
|---|---|---|---|---|
| None | — | — | — | — |

## Hybrid measurement run — 2026-12-14T12:03:23+00:00

Python 3.13.9; 72 in-scope and 15 out-of-scope queries; top-k=3; 10,000 paired topic-cluster bootstrap replicates, seed 20261214.

Embedding: `sentence-transformers/all-MiniLM-L6-v2`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; cross-encoder minimum logit: -8.00; candidate limit: 12. Baseline is current BM25 with stop-word filtering; hybrid combines enhanced BM25 and vector retrieval using reciprocal rank fusion, then reranks and filters.

| Input | SHA-256 |
|---|---|
| `data/documents.json` | `e01b3e6a896c16e26d8b30f7110f37a4cb89389db2fb1c9475b6317c68a37874` |
| `data/evaluation.json` | `18364c120514684f0ad4801e5e446bd69407dfd520dea437f8369ed361d554cd` |
| `data/out_of_scope.json` | `9be5dc91211b79bff8fd435194cea43fd57a1c710c6fb0b06b96588a0c9eebf7` |
| `rag/retrieval.py` | `70d85515c18465ef7ecbd22329d2551a349e3bb7716343bd4a5db3a88b9cbe39` |
| `rag/hybrid.py` | `5ce4a2621787330a8a9ebc11e27a9a971d1f313e67862f54d5231dd4932bf080` |
| `scripts/evaluate.py` | `b8103331bcd3687f62e77f68c89067a31a62b573b970c5ffa5709931ef724e16` |
| `scripts/evaluate_hybrid.py` | `f993bb82f819a19b66998fcd5fdbfd273959117ef6c800777969c2197292b1c6` |

| Condition | n | Mode | Hit@1 | Recall@3 |
|---|---:|---|---:|---:|
| all | 72 | BM25 | 63.89% | 73.61% |
| all | 72 | hybrid + reranker | 97.22% | 97.22% |
| standard | 24 | BM25 | 100.00% | 100.00% |
| standard | 24 | hybrid + reranker | 100.00% | 100.00% |
| terminology | 24 | BM25 | 25.00% | 45.83% |
| terminology | 24 | hybrid + reranker | 100.00% | 100.00% |
| typo | 24 | BM25 | 66.67% | 75.00% |
| typo | 24 | hybrid + reranker | 91.67% | 91.67% |

| Metric | Absolute change (pp) | Relative change | 95% relative CI |
|---|---:|---:|---:|
| hit@1 | +33.33 | 52.17% | [32.69%, 78.95%] |
| recall@3 | +23.61 | 32.08% | [16.95%, 52.17%] |

| Mode | Out-of-scope false-match rate | False-match IDs | p50 latency (ms) | p95 latency (ms) |
|---|---:|---|---:|---:|
| BM25 | 26.67% | o11, o12, o14, o15 | 0.01 | 0.03 |
| hybrid + reranker | 13.33% | o12, o15 | 13.27 | 192.62 |

Latency is one sequential local pass excluding model loading, indexing and generation; not a production benchmark. False-match rate is the fraction of unanswerable queries returning any passage. Bootstrap uncertainty and benchmark construction limitations remain as described above; these are synthetic development sets, not independent holdouts.

| Regression query | Metric(s) | Relevant | BM25 top 3 | Hybrid top 3 |
|---|---|---|---|---|
| None | — | — | — | — |
