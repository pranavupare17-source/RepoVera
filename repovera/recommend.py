"""Similar-change recommendation and architectural hub analysis."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

from repovera.bm25 import code_tokenize
from repovera.chunker import CodeChunk
from repovera.dense import DenseIndex
from repovera.embedder import Embedder
from repovera.graph import CodeGraph


@dataclass
class ChangeRecommendation:
    chunk: CodeChunk
    score: float
    reasons: list[str] = field(default_factory=list)
    suggested_action: str = ""
    risk_level: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.chunk.qualified_name,
            "file": self.chunk.file,
            "citation": self.chunk.citation,
            "start_line": self.chunk.start_line,
            "end_line": self.chunk.end_line,
            "type": self.chunk.type,
            "language": self.chunk.language,
            "score": round(self.score, 4),
            "risk_level": self.risk_level,
            "reasons": self.reasons,
            "suggested_action": self.suggested_action,
            "chunk": self.chunk.to_dict(),
        }


def recommend_similar_changes(
    target_symbol_or_query: str,
    chunks: list[CodeChunk],
    dense_index: DenseIndex,
    embedder: Embedder,
    code_graph: CodeGraph,
    k: int = 6,
) -> dict[str, Any]:
    """Recommend sibling/similar symbols that often require parallel updates when target changes."""
    if not chunks:
        return {"target": None, "recommendations": []}

    target_chunk: Optional[CodeChunk] = None
    target_node = code_graph.resolve_symbol(target_symbol_or_query)
    if target_node and target_node in code_graph.chunk_by_node:
        target_chunk = code_graph.chunk_by_node[target_node]

    if target_chunk is None:
        # Fallback: find best matching chunk via dense search
        hits = dense_index.search(target_symbol_or_query, embedder=embedder, k=1)
        if hits:
            target_chunk = hits[0].chunk
            target_node = code_graph.node_by_chunk.get(target_chunk.id)

    if target_chunk is None:
        return {"target": None, "recommendations": []}

    target_tokens = set(code_tokenize(target_chunk.embedding_text))
    target_decs = set(target_chunk.decorators or [])

    # Collect graph relationships of the target
    target_callees: set[str] = set()
    target_callers: set[str] = set()
    target_bases: set[str] = set()
    if target_node and target_node in code_graph.graph:
        for _, v, d in code_graph.graph.out_edges(target_node, data=True):
            if d.get("type") == "CALLS":
                target_callees.add(v)
            elif d.get("type") == "INHERITS":
                target_bases.add(v)
        for u, _, d in code_graph.graph.in_edges(target_node, data=True):
            if d.get("type") == "CALLS":
                target_callers.add(u)

    # Dense semantic similarity candidates
    pool_k = min(max(k * 5, 25), len(chunks))
    dense_hits = dense_index.search(target_chunk.embedding_text[:480], embedder=embedder, k=pool_k)
    dense_cos_by_id = {h.chunk.id: float(h.cosine_score) for h in dense_hits}

    candidates: dict[str, tuple[CodeChunk, float, list[str]]] = {}

    def add_signal(ch: CodeChunk, weight: float, reason: str) -> None:
        if ch.id == target_chunk.id or ch.type == "block":
            return
        if ch.id not in candidates:
            candidates[ch.id] = (ch, 0.0, [])
        cur_ch, cur_s, reasons = candidates[ch.id]
        if reason not in reasons:
            reasons.append(reason)
        candidates[ch.id] = (cur_ch, cur_s + weight, reasons)

    # 1. Semantic + lexical similarity
    for h in dense_hits:
        ch = h.chunk
        if ch.id == target_chunk.id or ch.type == "block":
            continue
        cos_val = float(h.cosine_score)
        if cos_val > 0.25:
            add_signal(ch, cos_val * 0.85, f"Semantic similarity ({cos_val:.2f})")
        ch_tokens = set(code_tokenize(ch.embedding_text))
        if target_tokens and ch_tokens:
            jacc = len(target_tokens & ch_tokens) / max(1, len(target_tokens | ch_tokens))
            if jacc >= 0.14:
                add_signal(ch, jacc * 0.7, f"Shared code vocabulary ({int(jacc * 100)}% overlap)")

    # 2. Structural siblings (same parent class or same file)
    for ch in chunks:
        if ch.id == target_chunk.id or ch.type == "block":
            continue
        if target_chunk.parent and ch.parent == target_chunk.parent and ch.file == target_chunk.file:
            add_signal(ch, 0.45, f"Sibling in `{target_chunk.parent}`")
        elif ch.file == target_chunk.file and ch.type == target_chunk.type:
            add_signal(ch, 0.18, f"Co-located in `{ch.file}`")
        if target_decs and set(ch.decorators or []) & target_decs:
            shared_d = ", ".join(sorted(target_decs & set(ch.decorators or [])))
            add_signal(ch, 0.35, f"Shared decorator `{shared_d}`")

    # 3. Shared callees / shared callers / inheritance peers in CodeGraph
    for callee in target_callees:
        callee_kind = code_graph.graph.nodes[callee].get("kind")
        if callee_kind in {"external", "module"}:
            continue
        callee_name = code_graph.graph.nodes[callee].get("qualified_name", callee)
        for u, _, d in code_graph.graph.in_edges(callee, data=True):
            if d.get("type") == "CALLS" and u in code_graph.chunk_by_node:
                add_signal(code_graph.chunk_by_node[u], 0.42, f"Calls shared dependency `{callee_name}`")

    for caller in target_callers:
        caller_name = code_graph.graph.nodes[caller].get("qualified_name", caller)
        for _, v, d in code_graph.graph.out_edges(caller, data=True):
            if d.get("type") == "CALLS" and v in code_graph.chunk_by_node:
                add_signal(code_graph.chunk_by_node[v], 0.30, f"Co-called by `{caller_name}`")

    # Sort and build recommendations
    ranked = sorted(candidates.values(), key=lambda item: item[1], reverse=True)[:k]
    recs: list[ChangeRecommendation] = []
    for ch, sc, reasons in ranked:
        node_id = code_graph.node_by_chunk.get(ch.id)
        in_deg = code_graph.symbol_indegree(node_id) if node_id else 0
        risk = "high" if (sc >= 0.85 or in_deg >= 3) else ("medium" if sc >= 0.45 else "low")
        action = f"Review `{ch.qualified_name}` for parallel updates or contract alignment with `{target_chunk.qualified_name}`."
        recs.append(
            ChangeRecommendation(
                chunk=ch,
                score=sc,
                reasons=reasons[:3],
                suggested_action=action,
                risk_level=risk,
            )
        )

    return {
        "target": {
            "symbol": target_chunk.qualified_name,
            "file": target_chunk.file,
            "citation": target_chunk.citation,
            "type": target_chunk.type,
        },
        "recommendations": [r.to_dict() for r in recs],
    }


def compute_repo_insights(chunks: list[CodeChunk], files: list[str], code_graph: CodeGraph) -> dict[str, Any]:
    """Compute language breakdown, top architectural hubs, and entry orchestrators."""
    lang_counter: Counter[str] = Counter()
    for ch in chunks:
        lang_counter[ch.language or "text"] += 1

    hubs: list[dict[str, Any]] = []
    orchestrators: list[dict[str, Any]] = []

    for node_id, data in code_graph.graph.nodes(data=True):
        kind = data.get("kind")
        if kind in {"file", "module", "external"}:
            continue
        in_deg = code_graph.symbol_indegree(node_id)
        out_deg = sum(1 for _, _, d in code_graph.graph.out_edges(node_id, data=True) if d.get("type") == "CALLS")
        info = {
            "symbol": data.get("qualified_name", data.get("name", node_id)),
            "file": data.get("file", ""),
            "kind": kind,
            "start_line": data.get("start_line"),
            "end_line": data.get("end_line"),
            "citation": f"[{data.get('file')}:{data.get('start_line')}-{data.get('end_line')}]"
            if data.get("file") and data.get("start_line")
            else None,
            "in_degree": in_deg,
            "out_degree": out_deg,
        }
        if in_deg > 0:
            hubs.append(info)
        if out_deg >= 2 and in_deg <= 1:
            orchestrators.append(info)

    hubs.sort(key=lambda x: (-x["in_degree"], x["out_degree"]))
    orchestrators.sort(key=lambda x: (-x["out_degree"], x["in_degree"]))

    return {
        "file_count": len(files),
        "chunk_count": len(chunks),
        "languages": [{"language": lg, "chunks": cnt} for lg, cnt in lang_counter.most_common(12)],
        "top_hubs": hubs[:8],
        "entry_orchestrators": orchestrators[:6],
    }
