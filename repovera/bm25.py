"""Pure-Python code-aware Okapi BM25 inverted index (Section III-F)."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from repovera.chunker import CodeChunk

BM25_K1 = 1.5
BM25_B = 0.75

_IDENT_RE = re.compile(r"[a-zA-Z0-9_]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def code_tokenize(text: str) -> list[str]:
    """Extract [a-zA-Z0-9_]+ tokens and split snake_case and camelCase while keeping originals.

    Examples:
      verify_token -> ['verify_token', 'verify', 'token']
      DatabasePool -> ['databasepool', 'database', 'pool']
    """
    tokens: list[str] = []
    for raw in _IDENT_RE.findall(text or ""):
        low = raw.lower()
        tokens.append(low)

        # Split snake_case segments
        snake_parts = [p for p in raw.split("_") if p]
        if len(snake_parts) > 1:
            for part in snake_parts:
                part_low = part.lower()
                if part_low != low:
                    tokens.append(part_low)
                # Also split camelCase inside snake segments
                camel_sub = _CAMEL_RE.findall(part)
                if len(camel_sub) > 1:
                    for sub in camel_sub:
                        sub_l = sub.lower()
                        if sub_l != part_low:
                            tokens.append(sub_l)
        else:
            camel_parts = _CAMEL_RE.findall(raw)
            if len(camel_parts) > 1:
                for part in camel_parts:
                    p_low = part.lower()
                    if p_low != low:
                        tokens.append(p_low)
    return tokens


@dataclass
class BM25Hit:
    chunk: CodeChunk
    score: float
    rank: int


class BM25Index:
    """Pure-Python Okapi BM25 inverted index with code-aware tokenization."""

    def __init__(
        self,
        chunks: list[CodeChunk],
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)
        self.doc_lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0
        self._build()

    def _build(self) -> None:
        if self.n_docs == 0:
            return
        total_len = 0
        for doc_idx, chunk in enumerate(self.chunks):
            toks = code_tokenize(chunk.embedding_text)
            self.doc_lengths.append(len(toks))
            total_len += len(toks)
            tf = Counter(toks)
            for term, freq in tf.items():
                self.postings[term].append((doc_idx, freq))

        self.avgdl = total_len / self.n_docs if self.n_docs else 1.0
        if self.avgdl <= 0:
            self.avgdl = 1.0

        # Eq. 4: IDF(q_i) = ln((N - n(q_i) + 0.5) / (n(q_i) + 0.5) + 1)
        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, k: int = 8) -> list[BM25Hit]:
        """Score matching documents using Okapi BM25 (Eq. 5)."""
        if self.n_docs == 0 or k <= 0:
            return []

        q_tokens = code_tokenize(query)
        if not q_tokens:
            return []

        # Deduplicate query terms while preserving order (or accumulate per query term occurrence)
        scores: dict[int, float] = defaultdict(float)
        for q_term in set(q_tokens):
            plist = self.postings.get(q_term)
            if not plist:
                continue
            idf = self.idf[q_term]
            for doc_idx, tf in plist:
                dl = self.doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
        return [
            BM25Hit(chunk=self.chunks[doc_idx], score=float(score), rank=rank)
            for rank, (doc_idx, score) in enumerate(ranked, start=1)
        ]
