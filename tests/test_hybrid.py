import io
import json
from unittest.mock import patch
from urllib.error import URLError

import pytest

from rag.generation import generate_answer
from rag.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag.retrieval import Hit


class FakeEncoder:
    def encode(self, texts, normalize_embeddings):
        assert normalize_embeddings
        return [[float(len(text)), 1.0] for text in texts]


class FakeCollection:
    def __init__(self):
        self.added = None

    def add(self, **kwargs):
        self.added = kwargs

    def query(self, **kwargs):
        return {"ids": [["irrelevant", "relevant"]], "distances": [[0.1, 0.2]]}


class FakeReranker:
    def predict(self, pairs):
        return [3.0 if "credential" in text else -10.0 for _, text in pairs]


@pytest.fixture
def hybrid():
    return HybridRetriever(
        [
            {"id": "irrelevant", "text": "A discussion about the weather."},
            {"id": "relevant", "text": "Store credentials in the approved secret manager."},
        ],
        encoder=FakeEncoder(), reranker=FakeReranker(), collection=FakeCollection(),
    )


def test_fusion_combines_rankings_and_breaks_ties_by_id():
    assert reciprocal_rank_fusion([["b", "a"], ["a", "b"]], 2) == ["a", "b"]
    assert reciprocal_rank_fusion([["b", "a"], ["a"]], 1) == ["a"]


def test_reranker_orders_and_filters_candidates(hybrid):
    results = hybrid.search("where do I store passwords")
    assert [hit.document_id for hit in results] == ["relevant"]
    assert hybrid.collection.added["ids"] == ["irrelevant", "relevant"]
    assert hybrid.search("") == []
    with pytest.raises(ValueError):
        hybrid.search("password", k=0)


def test_reranker_receives_expanded_query(hybrid):
    seen = []
    hybrid.reranker.predict = lambda pairs: seen.extend(pairs) or [1.0] * len(pairs)
    hybrid.search("where do I store passwords")
    assert all("credentials" in query for query, _ in seen)


def test_no_candidate_passes_threshold(hybrid):
    hybrid.min_score = 4
    assert hybrid.search("password") == []


def test_rejects_nonfinite_reranker_score(hybrid):
    hybrid.reranker.predict = lambda pairs: [float("nan")] * len(pairs)
    with pytest.raises(ValueError, match="non-finite"):
        hybrid.search("password")


def test_local_generation_request_uses_passages_and_model():
    response = io.BytesIO(json.dumps({
        "choices": [{"message": {"content": "Reset your credential. [relevant]"}}]
    }).encode())
    with patch("rag.generation.build_opener") as build_opener:
        opener = build_opener.return_value
        opener.open.return_value = response
        result = generate_answer(
            "How do I log in?", [Hit("relevant", 1.0, "Reset your credential.")],
            base_url="http://localhost:11434/v1", model="example",
        )
    request = opener.open.call_args.args[0]
    body = json.loads(request.data)
    assert request.full_url == "http://localhost:11434/v1/chat/completions"
    assert body["model"] == "example"
    assert "fictional" in body["messages"][0]["content"]
    assert "[relevant] Reset your credential." in body["messages"][1]["content"]
    assert result == "Reset your credential. [relevant]"


def test_remote_generation_and_missing_sources_are_rejected():
    with pytest.raises(ValueError, match="local"):
        generate_answer("question", [Hit("id", 1, "text")], base_url="https://example.com/v1")
    with pytest.raises(ValueError, match="passage"):
        generate_answer("question", [])


def test_unavailable_model_server_fails_explicitly():
    with patch("rag.generation.build_opener") as build_opener:
        build_opener.return_value.open.side_effect = URLError("connection refused")
        with pytest.raises(RuntimeError, match="Could not reach"):
            generate_answer("question", [Hit("id", 1, "text")])
