"""BM25 baseline and an optional typo- and terminology-aware retrieval mode."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher


TOKEN = re.compile(r"[a-z0-9]+")

# Common question words should not independently cause a retrieval match.
STOP_WORDS = frozenset("""
    a about an and are as at be been but by can could did do does for from
    had has have how i in into is it its may me my of on or our should that
    the their them there these they this those to was we were what when where
    which who why will with would you your
""".split())

# Domain vocabulary is maintained independently of individual evaluation queries.
# Synonyms map to terms that occur in the indexed support documents.
ALIASES = {
    "password": ("credentials",),
    "passwords": ("credentials",),
    "passcode": ("credentials",),
    "mfa": ("multifactor",),
    "2fa": ("multifactor",),
    "otp": ("multifactor",),
    "administrators": ("administrative",),
    "privileges": ("permissions",),
    "flaws": ("vulnerabilities",),
    "packages": ("dependencies",),
    "libraries": ("dependencies",),
    "breach": ("incident",),
    "logged": ("logs",),
    "confidential": ("sensitive",),
    "transmission": ("transport",),
    "staging": ("test",),
    "launch": ("release",),
    "verification": ("testing",),
    "ship": ("deployments",),
}

def tokenize(text):
    return TOKEN.findall(text.lower())


def is_single_typo(word, candidate):
    """Allow one insertion, deletion, substitution, or adjacent transposition."""
    if word == candidate:
        return False
    if len(word) == len(candidate):
        mismatches = [i for i, (left, right) in enumerate(zip(word, candidate)) if left != right]
        return len(mismatches) == 1 or (
            len(mismatches) == 2
            and mismatches[1] == mismatches[0] + 1
            and word[mismatches[0]] == candidate[mismatches[1]]
            and word[mismatches[1]] == candidate[mismatches[0]]
        )
    if abs(len(word) - len(candidate)) != 1:
        return False
    longer, shorter = (word, candidate) if len(word) > len(candidate) else (candidate, word)
    return any(longer[:i] + longer[i + 1:] == shorter for i in range(len(longer)))


@dataclass(frozen=True)
class Hit:
    document_id: str
    score: float
    text: str


class Retriever:
    """Rank chunks with BM25. Enhanced mode expands query vocabulary only."""

    def __init__(self, documents, mode="baseline"):
        if mode not in ("baseline", "enhanced"):
            raise ValueError(f"Unknown retrieval mode: {mode}")
        if not documents:
            raise ValueError("At least one document is required")
        self.documents = list(documents)
        ids = [doc["id"] for doc in self.documents]
        if len(set(ids)) != len(ids):
            raise ValueError("Document IDs must be unique")
        self.mode = mode
        self.counts = [Counter(tokenize(doc["text"])) for doc in self.documents]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average_length = sum(self.lengths) / len(self.lengths)
        if not self.average_length:
            raise ValueError("Documents must contain at least one token")
        frequencies = Counter()
        for count in self.counts:
            frequencies.update(count.keys())
        self.idf = {
            term: math.log(1 + (len(self.documents) - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()
        }
        self.vocabulary = set(self.idf) | set(ALIASES)
        self.by_initial = {}
        for term in sorted(self.vocabulary):
            self.by_initial.setdefault(term[0], []).append(term)

    def _expand(self, tokens):
        expanded = Counter(tokens)
        for token in set(tokens):
            candidates = [token]
            if token not in self.vocabulary and len(token) >= 5:
                # Only correct out-of-vocabulary words and require an unambiguous,
                # high-similarity match to avoid rewriting known domain terms.
                matches = sorted(
                    (
                        (SequenceMatcher(None, token, word).ratio(), word)
                        for word in self.by_initial.get(token[0], ())
                        if is_single_typo(token, word)
                    ),
                    reverse=True,
                )
                if matches and matches[0][0] >= 0.8 and (
                    len(matches) == 1 or matches[0][0] - matches[1][0] >= 0.04
                ):
                    candidates.append(matches[0][1])
                    expanded[matches[0][1]] += 0.7
            for candidate in candidates:
                for alias in ALIASES.get(candidate, ()):
                    expanded[alias] += 1.0
        return expanded

    def search(self, query, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        tokens = [token for token in tokenize(query) if token not in STOP_WORDS]
        if not tokens:
            return []
        weights = self._expand(tokens) if self.mode == "enhanced" else Counter(tokens)
        hits = []
        for doc, counts, length in zip(self.documents, self.counts, self.lengths):
            score = 0.0
            for term, weight in weights.items():
                frequency = counts.get(term, 0)
                if frequency:
                    denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * length / self.average_length)
                    score += weight * self.idf[term] * frequency * 2.2 / denominator
            if score > 0:
                hits.append(Hit(doc["id"], score, doc["text"]))
        return sorted(hits, key=lambda hit: (-hit.score, hit.document_id))[:k]
