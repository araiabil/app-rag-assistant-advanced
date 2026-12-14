# Application security policy RAG demo

This example combines BM25 keyword search, ChromaDB vector search using
`sentence-transformers/all-MiniLM-L6-v2`, reciprocal-rank fusion, and the
`cross-encoder/ms-marco-MiniLM-L-6-v2` reranker. The Streamlit UI sends the
selected support passages and the question to a **local** OpenAI-compatible
chat endpoint. By default it uses Ollama's `llama3.2`.

**The policies and questions are fictional examples.** They are not your
organization's approved policies and must not be used to make security or
compliance decisions. Answers and citations are not automatically verified.
Replace the corpus with authorized, current policies and independently evaluate
the system before any real use.

## Setup

Use Python 3.10–3.13, an existing local Ollama installation, and enough disk
space for the Python dependencies and models. From the project root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull llama3.2
```

Start Ollama using your operating system's Ollama application or run
`ollama serve` in a separate terminal if it is not already running. The app
uses `http://127.0.0.1:11434/v1` and `llama3.2` by default. To use a different
local OpenAI-compatible server or a model installed there:

```sh
export RAG_LLM_BASE_URL=http://127.0.0.1:11434/v1
export RAG_LLM_MODEL=llama3.2
streamlit run app.py --server.address 127.0.0.1
```

The base URL is restricted to localhost, 127.0.0.1 or ::1: no documents or
questions are intentionally sent to a remote LLM. Embedding and reranking
weights are downloaded from the model provider on first use; subsequent runs
use the local model cache. Chroma uses an in-memory collection and reindexes
the corpus at startup; it does not persist vectors between app restarts.

Ask a question such as **Where must teams store application credentials?** The app displays
the generated answer and its retrieved passages. Try **What is the capital of
France?** to exercise no-match handling. The cross-encoder threshold is a
heuristic, not a calibrated probability or guarantee: unsupported questions
can still retrieve passages and a local LLM can still hallucinate. Review
sources and never treat this demo as a security boundary.

## Evaluate

```sh
python -m pytest -q
python -m scripts.evaluate_hybrid
```

The evaluation downloads models on first use and appends measurements to
`RAG_REPORT.md`. It compares the BM25 baseline with hybrid retrieval on the
same synthetic questions; it does not call the LLM or evaluate generated
answers. To print without appending, add `--no-report`. The old lexical-only
benchmark remains available as `python -m scripts.evaluate`.

The [evaluation report](RAG_REPORT.md) describes the current policy dataset,
stack, metrics, experiment history, and limitations. The hybrid threshold was
initially selected on a different synthetic dataset and is not calibrated for
security policy questions.

The current directory is not a Git repository; Git and GitHub can be used
separately to version and host the project. This demo does not initialize or
publish a repository automatically.
