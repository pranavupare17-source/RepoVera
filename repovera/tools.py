"""Six read-only codebase inspection tools for the ReAct agent (Section III-I, Table III)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from repovera.chunker import CodeChunk
from repovera.dense import DenseIndex
from repovera.embedder import Embedder
from repovera.graph import CodeGraph


@dataclass
class RepoToolbox:
    """Holds active repository indexes and exposes the 6 tools from Table III."""

    chunks: list[CodeChunk]
    dense_index: DenseIndex
    embedder: Embedder
    code_graph: CodeGraph
    registry: dict[str, Callable[..., dict[str, Any]]] = field(init=False)

    def __post_init__(self) -> None:
        self.registry = {
            "code_search": self.code_search,
            "view_symbol": self.view_symbol,
            "get_callers": self.get_callers,
            "get_callees": self.get_callees,
            "find_call_path": self.find_call_path,
            "get_blast_radius": self.get_blast_radius,
        }

    def _chunk_for_node(self, node_info: dict[str, Any]) -> list[CodeChunk]:
        cid = node_info.get("chunk_id")
        if cid and cid in self.code_graph.chunks_by_id:
            return [self.code_graph.chunks_by_id[cid]]
        return []

    def code_search(self, query: str, k: int = 5) -> dict[str, Any]:
        """FAISS dense cosine search over chunks with AST symbol boost."""
        hits = self.dense_index.search(query, embedder=self.embedder, k=k)
        chunks = [h.chunk for h in hits]
        lines = []
        for h in hits:
            c = h.chunk
            lines.append(f"{c.citation} {c.qualified_name} (score={h.score:.3f}): {c.header}")
        return {
            "ok": True,
            "tool": "code_search",
            "summary": "\n".join(lines) if lines else "No matching chunks found.",
            "citations": [c.citation for c in chunks],
            "chunks": chunks,
            "results": [{"citation": h.chunk.citation, "symbol": h.chunk.qualified_name, "score": round(h.score, 4)} for h in hits],
        }

    def view_symbol(self, symbol: str) -> dict[str, Any]:
        """AST lookup: full source, parameters, docstring, and citation of a symbol."""
        node_id = self.code_graph.resolve_symbol(symbol)
        if not node_id or node_id not in self.code_graph.chunk_by_node:
            # Fallback search in chunks by name / qualified_name
            s_low = (symbol or "").strip().lower()
            matched = [
                c for c in self.chunks
                if c.qualified_name.lower() == s_low or c.name.lower() == s_low
            ]
            if not matched:
                return {
                    "ok": False,
                    "tool": "view_symbol",
                    "summary": f"Symbol '{symbol}' not found in AST index.",
                    "citations": [],
                    "chunks": [],
                }
            chunk = matched[0]
        else:
            chunk = self.code_graph.chunk_by_node[node_id]

        summary = (
            f"{chunk.citation} {chunk.qualified_name}{chunk.parameters}\n"
            f"Docstring: {chunk.docstring or '(none)'}\n"
            f"Source:\n{chunk.source}"
        )
        return {
            "ok": True,
            "tool": "view_symbol",
            "summary": summary,
            "citations": [chunk.citation],
            "chunks": [chunk],
            "symbol": chunk.qualified_name,
        }

    def get_callers(self, symbol: str) -> dict[str, Any]:
        """Graph incoming CALLS edges: upstream callers and call sites."""
        res = self.code_graph.get_callers(symbol)
        if not res.get("found"):
            return {
                "ok": False,
                "tool": "get_callers",
                "summary": f"Symbol '{symbol}' not found in call graph.",
                "citations": [],
                "chunks": [],
                "callers": [],
            }
        target = res["target"]
        callers = res["callers"]
        touched: list[CodeChunk] = self._chunk_for_node(target)
        parts = []
        for c in callers:
            touched.extend(self._chunk_for_node(c))
            cite = c.get("citation") or ""
            line_note = f" at line {c['call_line']}" if c.get("call_line") else ""
            parts.append(f"{c['qualified_name']} {cite}{line_note}".strip())
        summary = (
            f"Callers of {target['qualified_name']} {target.get('citation') or ''}: "
            + ("; ".join(parts) if parts else "none found.")
        )
        citations = [c.citation for c in touched]
        return {
            "ok": True,
            "tool": "get_callers",
            "summary": summary,
            "citations": list(dict.fromkeys(citations)),
            "chunks": touched,
            "target": target,
            "callers": callers,
        }

    def get_callees(self, symbol: str) -> dict[str, Any]:
        """Graph outgoing CALLS edges: functions the target invokes."""
        res = self.code_graph.get_callees(symbol)
        if not res.get("found"):
            return {
                "ok": False,
                "tool": "get_callees",
                "summary": f"Symbol '{symbol}' not found in call graph.",
                "citations": [],
                "chunks": [],
                "callees": [],
            }
        src = res["source"]
        callees = res["callees"]
        touched: list[CodeChunk] = self._chunk_for_node(src)
        parts = []
        for c in callees:
            touched.extend(self._chunk_for_node(c))
            cite = c.get("citation") or ""
            parts.append(f"{c['qualified_name']} {cite}".strip())
        summary = (
            f"Callees of {src['qualified_name']} {src.get('citation') or ''}: "
            + ("; ".join(parts) if parts else "none found.")
        )
        return {
            "ok": True,
            "tool": "get_callees",
            "summary": summary,
            "citations": list(dict.fromkeys(c.citation for c in touched)),
            "chunks": touched,
            "source": src,
            "callees": callees,
        }

    def find_call_path(self, source: str, target: str) -> dict[str, Any]:
        """Graph shortest invocation sequence between two functions."""
        res = self.code_graph.shortest_call_path(source, target)
        if not res.get("found"):
            return {
                "ok": False,
                "found": False,
                "tool": "find_call_path",
                "summary": res.get("error", f"No path from {source} to {target}."),
                "citations": [],
                "chunks": [],
                "path": [],
            }
        touched: list[CodeChunk] = []
        chain = []
        for node_info in res["path"]:
            touched.extend(self._chunk_for_node(node_info))
            cite = f" {node_info['citation']}" if node_info.get("citation") else ""
            chain.append(f"{node_info['qualified_name']}{cite}")
        return {
            "ok": True,
            "found": True,
            "tool": "find_call_path",
            "summary": " -> ".join(chain),
            "citations": list(dict.fromkeys(c.citation for c in touched)),
            "chunks": touched,
            "path": res["path"],
            "hops": res["hops"],
        }

    def get_blast_radius(self, symbol: str, max_depth: int = 5) -> dict[str, Any]:
        """Reverse BFS giving impacted upstream tiers up to depth 5 (Algorithm 2)."""
        res = self.code_graph.blast_radius(symbol, max_depth=max_depth)
        if not res.get("found"):
            return {
                "ok": False,
                "found": False,
                "tool": "get_blast_radius",
                "summary": f"Symbol '{symbol}' not found in graph.",
                "citations": [],
                "chunks": [],
                "tiers": {},
            }
        target = res["target"]
        touched: list[CodeChunk] = self._chunk_for_node(target)
        tier_strs = []
        for depth, items in sorted(res["tiers"].items()):
            names = []
            for entry in items:
                u_info = entry["node"]
                touched.extend(self._chunk_for_node(u_info))
                cite = f" {u_info['citation']}" if u_info.get("citation") else ""
                names.append(f"{u_info['qualified_name']} ({entry['edge_type']}){cite}")
            tier_strs.append(f"Tier {depth}: " + ", ".join(names))
        summary = (
            f"Blast radius for {target['qualified_name']} {target.get('citation') or ''}: "
            f"{res['impacted_count']} impacted node(s). "
            + (" | ".join(tier_strs) if tier_strs else "No upstream dependents.")
        )
        return {
            "ok": True,
            "found": True,
            "tool": "get_blast_radius",
            "summary": summary,
            "citations": list(dict.fromkeys(c.citation for c in touched)),
            "chunks": touched,
            "target": target,
            "impacted_count": res["impacted_count"],
            "tiers": res["tiers"],
        }

    def list_tool_specs(self) -> list[dict[str, str]]:
        return [
            {"name": "code_search", "layer": "FAISS", "description": "Dense cosine search over chunks with symbol boost"},
            {"name": "view_symbol", "layer": "AST", "description": "Full source, parameters, docstring, and citation of a symbol"},
            {"name": "get_callers", "layer": "Graph", "description": "Incoming CALLS edges: upstream callers and call sites"},
            {"name": "get_callees", "layer": "Graph", "description": "Outgoing CALLS edges: functions the target invokes"},
            {"name": "find_call_path", "layer": "Graph", "description": "Shortest invocation sequence between two functions"},
            {"name": "get_blast_radius", "layer": "Graph", "description": "Reverse BFS giving impacted upstream tiers"},
        ]
