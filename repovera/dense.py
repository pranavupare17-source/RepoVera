"""Dense vector retrieval with L2-normalised FAISS IndexFlatIP and AST symbol boost (Section III-E)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

os.environ.setdefault("FAISS_OPT_LEVEL", "generic")
import faiss
import numpy as np

from repovera.chunker import CodeChunk
from repovera.embedder import Embedder, l2_normalize

SYMBOL_BOOST_LAMBDA = 0.35


@dataclass
class DenseHit:
    chunk: CodeChunk
    score: float
    cosine_score: float
    boosted: bool
    rank: int


def extract_query_tokens(query: str) -> set[str]:
    """Extract lower-cased alphanumeric tokens T_q for AST symbol boost (Eq. 3)."""
    return {tok.lower() for tok in re.findall(r"[a-zA-Z0-9_]+", query or "")}


class DenseIndex:
    """FAISS IndexFlatIP over L2-normalised chunk embeddings with AST symbol boost."""

    def __init__(
        self,
        chunks: list[CodeChunk],
        vectors: np.ndarray,
        embedder_name: str = "local",
    ) -> None:
        self.chunks = chunks
        self.embedder_name = embedder_name
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if len(vecs) > 0:
            vecs = l2_normalize(vecs)
        self.vectors = vecs
        self.dim = int(vecs.shape[1]) if len(vecs) > 0 else 384
        self.index = faiss.IndexFlatIP(self.dim)
        if len(vecs) > 0:
            self.index.add(vecs)

    @classmethod
    def build(
        cls,
        chunks: list[CodeChunk],
        embedder: Embedder,
        batch_size: int = 32,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> "DenseIndex":
        if not chunks:
            return cls([], np.zeros((0, embedder.dim), dtype=np.float32), embedder_name=embedder.name)
        payloads = [c.embedding_text for c in chunks]
        vectors = embedder.embed_texts(payloads, batch_size=batch_size, progress_cb=progress_cb)
        return cls(chunks, vectors, embedder_name=embedder.name)

    def search(
        self,
        query: str,
        embedder: Embedder,
        k: int = 8,
        symbol_boost: float = SYMBOL_BOOST_LAMBDA,
    ) -> list[DenseHit]:
        """Exact cosine search via IndexFlatIP over candidate pool min(max(4k, 30), N) + Eq. 3 boost."""
        n_total = len(self.chunks)
        if n_total == 0 or k <= 0:
            return []

        q_vec = l2_normalize(embedder.embed_query(query)).reshape(1, -1)
        pool_size = min(max(4 * k, 30), n_total)
        scores, indices = self.index.search(q_vec, pool_size)

        t_q = extract_query_tokens(query)
        candidates: list[tuple[float, float, bool, CodeChunk]] = []
        for cos_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= n_total:
                continue
            chunk = self.chunks[int(idx)]
            name_l = chunk.name.lower()
            parent_parts = {p.lower() for p in chunk.parent.split(".") if p}
            matched = (name_l in t_q) or (chunk.parent.lower() in t_q) or bool(parent_parts & t_q)
            boosted_score = float(cos_score) + (symbol_boost if matched else 0.0)
            candidates.append((boosted_score, float(cos_score), matched, chunk))

        candidates.sort(key=lambda item: item[0], reverse=True)
        hits: list[DenseHit] = []
        for rank, (b_score, c_score, matched, chunk) in enumerate(candidates[:k], start=1):
            hits.append(
                DenseHit(
                    chunk=chunk,
                    score=b_score,
                    cosine_score=c_score,
                    boosted=matched,
                    rank=rank,
                )
            )
        return hits

    def save(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(cache_dir / "dense.faiss"))
        meta = {"embedder_name": self.embedder_name, "dim": self.dim, "count": len(self.chunks)}
        (cache_dir / "dense_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, cache_dir: Path, chunks: list[CodeChunk]) -> "DenseIndex":
        index = faiss.read_index(str(cache_dir / "dense.faiss"))
        meta = json.loads((cache_dir / "dense_meta.json").read_text(encoding="utf-8"))
        inst = cls.__new__(cls)
        inst.chunks = chunks
        inst.embedder_name = meta.get("embedder_name", "local")
        inst.dim = int(meta.get("dim", index.d))
        inst.index = index
        inst.vectors = np.zeros((0, inst.dim), dtype=np.float32)
        return inst
