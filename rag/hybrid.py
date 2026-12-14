"""Hybrid BM25/vector retrieval followed by cross-encoder reranking."""

import math
from uuid import uuid4

from rag.retrieval import STOP_WORDS, Hit, Retriever, tokenize


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_MIN_SCORE = -8.0
RRF_CONSTANT = 60


def reciprocal_rank_fusion(rankings, limit):
    scores = {}
    for ranking in rankings:
        for rank, document_id in enumerate(ranking, start=1):
            scores[document_id] = scores.get(document_id, 0.0) + 1.0 / (RRF_CONSTANT + rank)
    return sorted(scores, key=lambda document_id: (-scores[document_id], document_id))[:limit]


class HybridRetriever:
    """Index locally, retrieve candidates by two methods, then score each query/passage pair."""

    def __init__(self, documents, *, encoder=None, reranker=None, collection=None,
                 min_score=DEFAULT_MIN_SCORE, candidate_limit=12):
        if not math.isfinite(min_score):
            raise ValueError("min_score must be finite")
        if candidate_limit < 1:
            raise ValueError("candidate_limit must be positive")
        self.documents = list(documents)
        self.lexical = Retriever(self.documents, "enhanced")
        self.by_id = {document["id"]: document for document in self.documents}
        self.min_score = min_score
        self.candidate_limit = candidate_limit

        if encoder is None or reranker is None:
            from sentence_transformers import CrossEncoder, SentenceTransformer
            if encoder is None:
                encoder = SentenceTransformer(EMBEDDING_MODEL)
            if reranker is None:
                reranker = CrossEncoder(RERANKER_MODEL)
        if collection is None:
            import chromadb
            self.client = chromadb.EphemeralClient()
            collection = self.client.create_collection(
                name=f"support-{uuid4().hex}", embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
        self.encoder = encoder
        self.reranker = reranker
        self.collection = collection
        vectors = self.encoder.encode(
            [document["text"] for document in self.documents],
            normalize_embeddings=True,
        )
        self.collection.add(
            ids=[document["id"] for document in self.documents],
            documents=[document["text"] for document in self.documents],
            embeddings=[list(map(float, vector)) for vector in vectors],
        )

    def search(self, query, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        if not query.strip():
            return []
        limit = min(self.candidate_limit, len(self.documents))
        lexical = [hit.document_id for hit in self.lexical.search(query, limit)]
        vector = self.encoder.encode([query], normalize_embeddings=True)
        result = self.collection.query(
            query_embeddings=[list(map(float, vector[0]))],
            n_results=limit, include=["distances"],
        )
        vector_ids = result["ids"][0]
        candidate_ids = reciprocal_rank_fusion([lexical, vector_ids], limit)
        if not candidate_ids:
            return []
        tokens = [token for token in tokenize(query) if token not in STOP_WORDS]
        expansions = sorted(set(self.lexical._expand(tokens)) - set(tokens))
        reranker_query = f"{query} {' '.join(expansions)}".strip()
        pairs = [(reranker_query, self.by_id[document_id]["text"]) for document_id in candidate_ids]
        scores = list(self.reranker.predict(pairs))
        if len(scores) != len(candidate_ids):
            raise ValueError("Reranker returned an unexpected number of scores")
        hits = []
        for document_id, score in zip(candidate_ids, scores):
            score = float(score)
            if not math.isfinite(score):
                raise ValueError("Reranker returned a non-finite score")
            if score >= self.min_score:
                hits.append(Hit(document_id, score, self.by_id[document_id]["text"]))
        return sorted(hits, key=lambda hit: (-hit.score, hit.document_id))[:k]
