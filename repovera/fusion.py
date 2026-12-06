"""Reciprocal Rank Fusion over dense, BM25, and graph in-degree channels (Section III-H)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from repovera.bm25 import BM25Hit, BM25Index
from repovera.chunker import CodeChunk
from repovera.dense import DenseHit, DenseIndex
from repovera.embedder import Embedder

RRF_K = 60
WEIGHT_DENSE = 1.0
WEIGHT_BM25 = 1.0
WEIGHT_GRAPH = 0.5


@dataclass
class FusedHit:
    chunk: CodeChunk
    rrf_score: float
    rank: int
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    graph_rank: Optional[int] = None
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    graph_indegree: int = 0

    def to_dict(self) -> dict:
        return {
            "chunk": self.chunk.to_dict(),
            "rrf_score": round(self.rrf_score, 6),
            "rank": self.rank,
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "graph_rank": self.graph_rank,
            "dense_score": round(self.dense_score, 4) if self.dense_score is not None else None,
            "bm25_score": round(self.bm25_score, 4) if self.bm25_score is not None else None,
            "graph_indegree": self.graph_indegree,
        }


def fuse_ranks(
    dense_hits: list[DenseHit],
    bm25_hits: list[BM25Hit],
    graph_ranked_chunks: Optional[list[tuple[CodeChunk, int, int]]] = None,
    k_top: int = 8,
    rrf_k: int = RRF_K,
    w_dense: float = WEIGHT_DENSE,
    w_bm25: float = WEIGHT_BM25,
    w_graph: float = WEIGHT_GRAPH,
) -> list[FusedHit]:
    """Combine ranked lists via Eq. 6 and preserve per-channel ranks for the UI rank matrix.

    graph_ranked_chunks: list of (CodeChunk, 1-indexed rank, in_degree)
    """
    acc: dict[str, FusedHit] = {}

    def _entry(chunk: CodeChunk) -> FusedHit:
        if chunk.id not in acc:
            acc[chunk.id] = FusedHit(chunk=chunk, rrf_score=0.0, rank=0)
        return acc[chunk.id]

    for hit in dense_hits:
        entry = _entry(hit.chunk)
        entry.dense_rank = hit.rank
        entry.dense_score = hit.score
        entry.rrf_score += w_dense * (1.0 / (rrf_k + hit.rank))

    for hit in bm25_hits:
        entry = _entry(hit.chunk)
        entry.bm25_rank = hit.rank
        entry.bm25_score = hit.score
        entry.rrf_score += w_bm25 * (1.0 / (rrf_k + hit.rank))

    if graph_ranked_chunks:
        for chunk, g_rank, indeg in graph_ranked_chunks:
            # Apply graph structural prior to candidates retrieved by dense/bm25 or top graph nodes
            entry = _entry(chunk)
            entry.graph_rank = g_rank
            entry.graph_indegree = indeg
            entry.rrf_score += w_graph * (1.0 / (rrf_k + g_rank))

    ordered = sorted(
        acc.values(),
        key=lambda h: (
            h.rrf_score,
            1 if (h.dense_rank is not None or h.bm25_rank is not None) else 0,
            -(h.dense_rank or 9999),
            -(h.bm25_rank or 9999),
        ),
        reverse=True,
    )[:k_top]

    for idx, hit in enumerate(ordered, start=1):
        hit.rank = idx
    return ordered


def hybrid_search(
    query: str,
    dense_index: DenseIndex,
    bm25_index: BM25Index,
    embedder: Embedder,
    graph_indegrees: Optional[dict[str, int]] = None,
    k: int = 8,
    candidate_k: int = 30,
) -> list[FusedHit]:
    """Run dense + BM25 + graph in-degree channels and combine via RRF (Eq. 6-7)."""
    n_chunks = len(dense_index.chunks)
    pool = min(max(4 * k, candidate_k), n_chunks) if n_chunks > 0 else 0
    dense_hits = dense_index.search(query, embedder=embedder, k=pool)
    bm25_hits = bm25_index.search(query, k=pool)

    # Rank candidate chunks (and top structural symbols) by graph in-degree (Eq. 7)
    graph_ranked: list[tuple[CodeChunk, int, int]] = []
    if graph_indegrees:
        scored_chunks: list[tuple[int, CodeChunk]] = []
        for c in dense_index.chunks:
            deg = graph_indegrees.get(c.id)
            if deg is None:
                deg = graph_indegrees.get(c.qualified_name, graph_indegrees.get(c.name, 0))
            if deg > 0:
                scored_chunks.append((deg, c))
        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        for g_rank, (deg, c) in enumerate(scored_chunks[:pool], start=1):
            graph_ranked.append((c, g_rank, deg))

    return fuse_ranks(dense_hits, bm25_hits, graph_ranked, k_top=k)
