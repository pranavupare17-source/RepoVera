"""Framework-free ThreadingHTTPServer REST API and index state manager (Section IV)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import networkx as nx
from dotenv import load_dotenv

from repovera.agent import _find_mentioned_symbols, run_react_agent
from repovera.auditor import audit_citations
from repovera.bm25 import BM25Index
from repovera.chunker import CodeChunk, chunk_repository
from repovera.dense import DenseIndex
from repovera.embedder import Embedder, get_embedder
from repovera.fusion import FusedHit, hybrid_search
from repovera.graph import CodeGraph
from repovera.ingest import RepoIngestionError, ingest_repository, parse_github_url
from repovera.recommend import compute_repo_insights, recommend_similar_changes
from repovera.router import route_query
from repovera.synth import synthesize_answer
from repovera.tools import RepoToolbox

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
DEFAULT_SAMPLE_REPO = PROJECT_ROOT / "tests" / "sample_repo"


@dataclass
class RepoBundle:
    cache_key: str
    source: str
    repo_name: str
    branch: str
    commit: str
    scan_dir: Path
    files: list[str]
    chunks: list[CodeChunk]
    dense_index: DenseIndex
    bm25_index: BM25Index
    code_graph: CodeGraph
    toolbox: RepoToolbox
    embedder: Embedder
    warnings: list[str] = field(default_factory=list)
    indexed_at: float = field(default_factory=time.time)
    from_cache: bool = False

    def known_symbols(self) -> set[str]:
        return set(self.code_graph.repo_symbols.keys()) | set(self.code_graph.repo_qualified.keys())

    def example_questions(self) -> list[dict[str, str]]:
        """Generate adaptive example questions tailored to the currently indexed repository."""
        top_sym = self.code_graph.most_called_symbol()
        top_qname = (
            self.code_graph.graph.nodes[top_sym].get("qualified_name", "")
            if top_sym and top_sym in self.code_graph.graph
            else ""
        )
        # Find a representative class/method and a connected pair
        fn_cands = [
            c.qualified_name
            for c in self.chunks
            if c.type in {"function", "method"} and not c.name.startswith("_") and len(c.name) >= 4
        ]
        sym_a = top_qname or (fn_cands[0] if fn_cands else "main")
        sym_b = next((s for s in fn_cands if s != sym_a), sym_a)

        # Pick a connected pair for shortest path if possible
        for u, v, d in self.code_graph.graph.edges(data=True):
            if d.get("type") == "CALLS":
                ud = self.code_graph.graph.nodes[u]
                vd = self.code_graph.graph.nodes[v]
                if ud.get("kind") in {"function", "method"} and vd.get("kind") in {"function", "method"}:
                    sym_a = vd.get("qualified_name", sym_a)
                    sym_b = ud.get("qualified_name", sym_b)
                    break

        return [
            {"label": f"Investigate {sym_a}", "query": f"Investigate how {sym_a} works and trace all callers", "mode": "auto"},
            {"label": f"Blast radius: {sym_a}", "query": f"Show blast radius if {sym_a} is modified", "mode": "auto"},
            {"label": f"Exact: {sym_b}", "query": sym_b, "mode": "auto"},
            {"label": "Architecture overview", "query": "How does this repository handle core request routing and errors?", "mode": "auto"},
        ]


def _normalize_url_key(target: str) -> str:
    gh = parse_github_url(target)
    if gh:
        b = f"@{gh.branch}" if gh.branch else ""
        s = f"/{gh.subpath}" if gh.subpath else ""
        return f"{gh.canonical_url.lower()}{b}{s}"
    return str(Path(target).expanduser().resolve()).lower() if Path(target).exists() else target.strip().lower()


class RepoManager:
    """Thread-safe manager holding active repository state, disk cache, and indexing progress."""

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR, embedder_kind: Optional[str] = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.repos_dir = self.cache_dir / "repos"
        self.repos_dir.mkdir(parents=True, exist_ok=True)
        self.url_map_path = self.cache_dir / "url_map.json"
        self.embedder_kind = embedder_kind
        self.embedder: Embedder = get_embedder(embedder_kind)

        self._lock = threading.RLock()
        self.active: Optional[RepoBundle] = None
        self.progress: dict[str, Any] = {
            "stage": "idle",
            "percent": 0,
            "message": "No repository indexed yet.",
            "done": False,
            "error": None,
            "target": None,
            "stats": {},
        }
        self._index_thread: Optional[threading.Thread] = None

    def _read_url_map(self) -> dict[str, str]:
        if self.url_map_path.exists():
            try:
                return json.loads(self.url_map_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _write_url_map(self, mapping: dict[str, str]) -> None:
        self.url_map_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    def _set_progress(
        self,
        stage: str,
        percent: int,
        message: str,
        done: bool = False,
        error: Optional[str] = None,
        target: Optional[str] = None,
        stats: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self.progress = {
                "stage": stage,
                "percent": max(0, min(100, int(percent))),
                "message": message,
                "done": done,
                "error": error,
                "target": target if target is not None else self.progress.get("target"),
                "stats": stats if stats is not None else self.progress.get("stats", {}),
            }

    def list_cached_repos(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for sub in sorted(self.cache_dir.iterdir()):
            meta_file = sub / "meta.json"
            if sub.is_dir() and meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    items.append(
                        {
                            "cache_key": sub.name,
                            "source": meta.get("source"),
                            "repo_name": meta.get("repo_name"),
                            "branch": meta.get("branch"),
                            "commit": meta.get("commit"),
                            "embedder": meta.get("embedder_name"),
                            "chunk_count": meta.get("chunk_count", 0),
                            "file_count": meta.get("file_count", 0),
                        }
                    )
                except Exception:
                    continue
        return items

    def _save_bundle_to_cache(self, bundle: RepoBundle) -> None:
        cdir = self.cache_dir / bundle.cache_key
        cdir.mkdir(parents=True, exist_ok=True)

        # Store scan_dir relative to project root if possible so cache stays portable
        try:
            rel_scan = bundle.scan_dir.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            rel_scan = str(bundle.scan_dir.resolve())

        meta = {
            "cache_key": bundle.cache_key,
            "source": bundle.source,
            "repo_name": bundle.repo_name,
            "branch": bundle.branch,
            "commit": bundle.commit,
            "scan_dir": rel_scan,
            "files": bundle.files,
            "warnings": bundle.warnings,
            "embedder_name": bundle.embedder.name,
            "indexed_at": bundle.indexed_at,
            "chunk_count": len(bundle.chunks),
            "file_count": len(bundle.files),
            "graph_stats": bundle.code_graph.stats(),
        }
        (cdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (cdir / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in bundle.chunks]),
            encoding="utf-8",
        )
        bundle.dense_index.save(cdir)
        bundle.code_graph.save(cdir)

        url_map = self._read_url_map()
        url_map[_normalize_url_key(bundle.source)] = bundle.cache_key
        gh = parse_github_url(bundle.source)
        if gh:
            url_map[_normalize_url_key(f"{gh.owner}/{gh.repo}")] = bundle.cache_key
            url_map[_normalize_url_key(gh.canonical_url)] = bundle.cache_key
        self._write_url_map(url_map)

    def _try_load_from_cache(self, target: str, branch: Optional[str] = None) -> Optional[RepoBundle]:
        lookup_target = target
        gh = parse_github_url(target)
        if gh and branch and not gh.branch:
            lookup_target = f"{gh.canonical_url}/tree/{branch}"

        url_map = self._read_url_map()
        key = url_map.get(_normalize_url_key(lookup_target))
        if not key and gh:
            key = url_map.get(_normalize_url_key(gh.canonical_url))
        if not key:
            return None

        cdir = self.cache_dir / key
        meta_path = cdir / "meta.json"
        if not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("embedder_name") != self.embedder.name:
                return None
            if branch and meta.get("branch") and branch != meta.get("branch"):
                return None
            scan_raw = meta.get("scan_dir", "")
            scan_dir = Path(scan_raw)
            if not scan_dir.is_absolute():
                scan_dir = (PROJECT_ROOT / scan_dir).resolve()
            if not scan_dir.exists():
                return None

            raw_chunks = json.loads((cdir / "chunks.json").read_text(encoding="utf-8"))
            chunks = [CodeChunk.from_dict(d) for d in raw_chunks]
            dense = DenseIndex.load(cdir, chunks)
            bm25 = BM25Index(chunks)
            cg = CodeGraph.load(cdir, chunks)
            toolbox = RepoToolbox(chunks=chunks, dense_index=dense, embedder=self.embedder, code_graph=cg)
            return RepoBundle(
                cache_key=key,
                source=meta["source"],
                repo_name=meta["repo_name"],
                branch=meta["branch"],
                commit=meta["commit"],
                scan_dir=scan_dir,
                files=meta["files"],
                chunks=chunks,
                dense_index=dense,
                bm25_index=bm25,
                code_graph=cg,
                toolbox=toolbox,
                embedder=self.embedder,
                warnings=meta.get("warnings", []),
                indexed_at=meta.get("indexed_at", time.time()),
                from_cache=True,
            )
        except Exception:
            return None

    def index_repository(
        self,
        target: str,
        branch: Optional[str] = None,
        use_cache: bool = True,
    ) -> RepoBundle:
        """Synchronously ingest, chunk, embed, build graph, cache, and activate repo."""
        full_target = target.strip()
        gh = parse_github_url(full_target)
        if gh and branch and not gh.branch:
            full_target = f"{gh.canonical_url}/tree/{branch}"

        self._set_progress("cloning", 5, f"Checking cache for {full_target}...", done=False, error=None, target=full_target)

        if use_cache:
            cached = self._try_load_from_cache(target, branch=branch)
            if cached is not None:
                with self._lock:
                    self.active = cached
                gstats = cached.code_graph.stats()
                self._set_progress(
                    "ready",
                    100,
                    f"Loaded {cached.repo_name} from cache ({len(cached.chunks)} chunks).",
                    done=True,
                    error=None,
                    target=full_target,
                    stats={
                        "files": len(cached.files),
                        "chunks": len(cached.chunks),
                        "nodes": gstats["nodes"],
                        "edges": gstats["edges"],
                        "cached": True,
                    },
                )
                return cached

        ingest_res = ingest_repository(
            full_target,
            repos_dir=self.repos_dir,
            progress_cb=lambda stg, pct, msg: self._set_progress(stg, pct, msg, target=full_target),
        )

        self._set_progress("parsing", 30, f"Parsing {len(ingest_res.files)} files with Tree-sitter...", target=full_target)
        chunks = chunk_repository(ingest_res.scan_dir, ingest_res.files)

        self._set_progress("embedding", 45, f"Embedding {len(chunks)} syntax chunks ({self.embedder.name})...", target=full_target)

        def on_emb_progress(done_n: int, total_n: int) -> None:
            pct = 45 + int((done_n / max(total_n, 1)) * 35)
            self._set_progress(
                "embedding",
                pct,
                f"Embedded {done_n}/{total_n} chunks...",
                target=full_target,
            )

        dense = DenseIndex.build(chunks, self.embedder, batch_size=32, progress_cb=on_emb_progress)
        bm25 = BM25Index(chunks)

        self._set_progress("graph", 85, "Building dependency knowledge graph...", target=full_target)
        cg = CodeGraph.build(ingest_res.scan_dir, ingest_res.files, chunks)
        toolbox = RepoToolbox(chunks=chunks, dense_index=dense, embedder=self.embedder, code_graph=cg)

        bundle = RepoBundle(
            cache_key=ingest_res.cache_key,
            source=ingest_res.source,
            repo_name=ingest_res.repo_name,
            branch=ingest_res.branch,
            commit=ingest_res.commit,
            scan_dir=ingest_res.scan_dir,
            files=ingest_res.files,
            chunks=chunks,
            dense_index=dense,
            bm25_index=bm25,
            code_graph=cg,
            toolbox=toolbox,
            embedder=self.embedder,
            warnings=ingest_res.warnings,
            from_cache=False,
        )
        self._save_bundle_to_cache(bundle)

        with self._lock:
            self.active = bundle

        gstats = cg.stats()
        self._set_progress(
            "ready",
            100,
            f"Indexed {bundle.repo_name}: {len(chunks)} chunks, {gstats['nodes']} nodes, {gstats['edges']} edges.",
            done=True,
            error=None,
            target=full_target,
            stats={
                "files": len(bundle.files),
                "chunks": len(bundle.chunks),
                "nodes": gstats["nodes"],
                "edges": gstats["edges"],
                "cached": False,
            },
        )
        return bundle

    def start_background_index(self, target: str, branch: Optional[str] = None, use_cache: bool = True) -> None:
        with self._lock:
            if self._index_thread and self._index_thread.is_alive():
                raise RuntimeError("An indexing job is already running. Please wait for it to finish.")
            self._set_progress("cloning", 2, f"Starting indexing for {target}...", done=False, error=None, target=target)

            def _worker() -> None:
                try:
                    self.index_repository(target, branch=branch, use_cache=use_cache)
                except Exception as exc:
                    self._set_progress(
                        "error",
                        0,
                        str(exc),
                        done=True,
                        error=str(exc),
                        target=target,
                    )

            t = threading.Thread(target=_worker, daemon=True)
            self._index_thread = t
            t.start()

    def ensure_default_loaded(self) -> None:
        if self.active is not None:
            return
        # Prefer cached pallets/flask or bottlepy/bottle if present, else sample_repo
        for candidate in ("https://github.com/pallets/flask", "https://github.com/bottlepy/bottle"):
            loaded = self._try_load_from_cache(candidate)
            if loaded is not None:
                with self._lock:
                    self.active = loaded
                gstats = loaded.code_graph.stats()
                self._set_progress(
                    "ready",
                    100,
                    f"Loaded {loaded.repo_name} from cache.",
                    done=True,
                    target=loaded.source,
                    stats={
                        "files": len(loaded.files),
                        "chunks": len(loaded.chunks),
                        "nodes": gstats["nodes"],
                        "edges": gstats["edges"],
                        "cached": True,
                    },
                )
                return
        if DEFAULT_SAMPLE_REPO.exists():
            self.index_repository(str(DEFAULT_SAMPLE_REPO), use_cache=True)


def _match_files_in_query(query: str, files: list[str]) -> list[str]:
    """Find repository file paths explicitly referenced by path or basename in the query."""
    q_low = (query or "").lower()
    tokens = set(re.findall(r"[A-Za-z0-9_./\\-]+", q_low))
    matched: list[str] = []
    for f in files:
        f_low = f.lower()
        bname = Path(f).name.lower()
        if f_low in tokens or f_low in q_low:
            matched.append(f)
        elif bname in tokens and len(bname) >= 4:
            matched.append(f)
    return matched


def _build_repo_overview_context(bundle: RepoBundle, query: str) -> str:
    """Provide grounded repository file/language overview when user asks repo-wide questions."""
    q_low = (query or "").lower()
    if not any(
        kw in q_low
        for kw in (
            "what files", "list files", "what languages", "which languages",
            "overview", "summarize this repo", "summary of the repo", "project structure",
            "what does this repo", "what is this repo",
        )
    ):
        return ""
    lang_counts: dict[str, int] = {}
    for ch in bundle.chunks:
        if ch.language:
            lang_counts[ch.language] = lang_counts.get(ch.language, 0) + 1
    top_langs = ", ".join(f"{lg} ({cnt})" for lg, cnt in sorted(lang_counts.items(), key=lambda x: -x[1])[:6])
    sample_files = ", ".join(bundle.files[:12]) + (" ..." if len(bundle.files) > 12 else "")
    return (
        f"Repository `{bundle.repo_name}` contains {len(bundle.files)} files and {len(bundle.chunks)} chunks. "
        f"Languages/formats: {top_langs}. Sample files: {sample_files}."
    )


def _build_collection_listing_context(
    bundle: RepoBundle,
    query: str,
) -> tuple[str, list[CodeChunk]]:
    """When user asks for 'all <topic/language/framework> codes/files', gather actual source chunks."""
    q_low = (query or "").lower()
    is_collection = any(
        p in q_low
        for p in ("give me all", "show all", "list all", "all the ", "all code", "all files", "every ")
    )
    if not is_collection:
        return "", []

    code_exts = {
        ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".c", ".cpp", ".cc", ".rs",
        ".rb", ".php", ".cs", ".kt", ".swift", ".scala", ".dart", ".lua", ".sh", ".sql",
        ".vue", ".svelte", ".html", ".css", ".scss",
    }
    topic_tokens = [
        t for t in re.findall(r"[a-z0-9_]+", q_low)
        if t not in {
            "give", "me", "all", "the", "show", "list", "every", "code", "codes",
            "file", "files", "in", "this", "repo", "repository", "of", "for", "with",
        }
    ]

    matched_chunks: list[CodeChunk] = []
    seen_files: set[str] = set()
    wants_react = "react" in topic_tokens or "jsx" in topic_tokens or "tsx" in topic_tokens

    for ch in bundle.chunks:
        ext = Path(ch.file).suffix.lower()
        if ext not in code_exts:
            continue
        haystack = (ch.file + "\n" + ch.header + "\n" + ch.source[:800]).lower()
        hit = False
        if wants_react:
            if (
                ext in {".jsx", ".tsx"}
                or "from 'react'" in haystack
                or 'from "react"' in haystack
                or "react" in ch.file.lower()
                or "usestate" in haystack
                or "useeffect" in haystack
                or (("return (" in haystack or "return(" in haystack) and ("</" in haystack or "/>" in haystack))
            ):
                hit = True
        elif topic_tokens:
            if any(tok in haystack or tok == ch.language.lower() for tok in topic_tokens):
                hit = True
        else:
            hit = True

        if hit and ch.file not in seen_files:
            seen_files.add(ch.file)
            matched_chunks.append(ch)
            if len(matched_chunks) >= 12:
                break

    if not matched_chunks:
        return "", []

    lines = [f"Matching source files/symbols for \"{query}\" ({len(matched_chunks)} found):"]
    for ch in matched_chunks:
        lines.append(f"- `{ch.file}` — `{ch.qualified_name}` ({ch.language}) {ch.citation}")
    return "\n".join(lines), matched_chunks


def _execute_search_route(
    bundle: RepoBundle,
    query: str,
    route: str,
    k: int = 8,
) -> dict[str, Any]:
    """Execute one retrieval route and return normalized hits + route-specific payload."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    retrieved_chunks: list[CodeChunk] = []
    graph_result: Optional[dict[str, Any]] = None
    agent_result: Optional[dict[str, Any]] = None
    extra_context = _build_repo_overview_context(bundle, query)
    col_ctx, col_chunks = _build_collection_listing_context(bundle, query)
    if col_ctx:
        extra_context = (extra_context + "\n\n" + col_ctx).strip()
    matched_files = _match_files_in_query(query, bundle.files)

    if route == "hybrid_rrf":
        indegs = bundle.code_graph.chunk_indegrees()
        fused: list[FusedHit] = hybrid_search(
            query,
            bundle.dense_index,
            bundle.bm25_index,
            bundle.embedder,
            graph_indegrees=indegs,
            k=k,
        )
        results = [h.to_dict() for h in fused]
        retrieved_chunks = [h.chunk for h in fused]

    elif route == "dense_faiss":
        dhits = bundle.dense_index.search(query, bundle.embedder, k=k)
        indegs = bundle.code_graph.chunk_indegrees()
        for h in dhits:
            results.append(
                {
                    "chunk": h.chunk.to_dict(),
                    "rrf_score": round(h.score, 4),
                    "rank": h.rank,
                    "dense_rank": h.rank,
                    "bm25_rank": None,
                    "graph_rank": None,
                    "dense_score": round(h.score, 4),
                    "bm25_score": None,
                    "graph_indegree": indegs.get(h.chunk.id, 0),
                }
            )
        retrieved_chunks = [h.chunk for h in dhits]

    elif route == "bm25_lexical":
        bhits = bundle.bm25_index.search(query, k=k)
        indegs = bundle.code_graph.chunk_indegrees()
        for h in bhits:
            results.append(
                {
                    "chunk": h.chunk.to_dict(),
                    "rrf_score": round(h.score, 4),
                    "rank": h.rank,
                    "dense_rank": None,
                    "bm25_rank": h.rank,
                    "graph_rank": None,
                    "dense_score": None,
                    "bm25_score": round(h.score, 4),
                    "graph_indegree": indegs.get(h.chunk.id, 0),
                }
            )
        retrieved_chunks = [h.chunk for h in bhits]

    elif route == "graph_traversal":
        q_low = query.lower()
        syms = _find_mentioned_symbols(query, bundle.toolbox)
        if not syms:
            # Fallback: use top dense hit's symbol so graph traversal still yields structural context
            dhits = bundle.dense_index.search(query, bundle.embedder, k=3)
            syms = [h.chunk.qualified_name for h in dhits if h.chunk.type != "block"]

        target_sym = syms[0] if syms else ""
        if ("path" in q_low or "between" in q_low) and len(syms) >= 2:
            tool_res = bundle.toolbox.find_call_path(syms[0], syms[1])
            graph_result = {"kind": "shortest_path", **tool_res}
        elif "callee" in q_low or "what does" in q_low and "call" in q_low:
            tool_res = bundle.toolbox.get_callees(target_sym)
            graph_result = {"kind": "callees", **tool_res}
        elif "caller" in q_low or "who calls" in q_low:
            tool_res = bundle.toolbox.get_callers(target_sym)
            graph_result = {"kind": "callers", **tool_res}
        else:
            tool_res = bundle.toolbox.get_blast_radius(target_sym, max_depth=5)
            graph_result = {"kind": "blast_radius", **tool_res}

        # Strip non-JSON CodeChunk objects from graph_result copy
        raw_chunks: list[CodeChunk] = graph_result.pop("chunks", [])
        extra_context = graph_result.get("summary", "")
        indegs = bundle.code_graph.chunk_indegrees()
        seen_ids: set[str] = set()
        deduped: list[CodeChunk] = []
        for c in raw_chunks:
            if c.id not in seen_ids:
                seen_ids.add(c.id)
                deduped.append(c)
        retrieved_chunks = deduped
        for idx, ch in enumerate(retrieved_chunks[: max(k, 20)], start=1):
            results.append(
                {
                    "chunk": ch.to_dict(),
                    "rrf_score": None,
                    "rank": idx,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "graph_rank": idx,
                    "dense_score": None,
                    "bm25_score": None,
                    "graph_indegree": indegs.get(ch.id, 0),
                }
            )

    elif route == "react_agent":
        ares = run_react_agent(query, bundle.toolbox, max_steps=6)
        agent_result = ares.to_dict()
        retrieved_chunks = ares.observed_chunks or []
        indegs = bundle.code_graph.chunk_indegrees()
        for idx, ch in enumerate(retrieved_chunks[: max(k, 20)], start=1):
            results.append(
                {
                    "chunk": ch.to_dict(),
                    "rrf_score": None,
                    "rank": idx,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "graph_rank": None,
                    "dense_score": None,
                    "bm25_score": None,
                    "graph_indegree": indegs.get(ch.id, 0),
                }
            )
        extra_context = ares.answer

    # If the query explicitly names repository file(s), ensure their chunks are surfaced
    if matched_files and route in {"hybrid_rrf", "dense_faiss", "bm25_lexical"}:
        matched_set = set(matched_files)
        in_file_chunks = [c for c in bundle.chunks if c.file in matched_set]
        if in_file_chunks:
            existing_ids = {c.id for c in retrieved_chunks}
            indegs = bundle.code_graph.chunk_indegrees()
            boosted_results: list[dict[str, Any]] = []
            boosted_chunks: list[CodeChunk] = []
            # Keep already-retrieved chunks from the named file first, then add remaining file chunks
            for item in results:
                if item["chunk"]["file"] in matched_set:
                    boosted_results.append(item)
            for ch in in_file_chunks:
                if ch.id not in {it["chunk"]["id"] for it in boosted_results}:
                    boosted_results.append(
                        {
                            "chunk": ch.to_dict(),
                            "rrf_score": 1.0,
                            "rank": len(boosted_results) + 1,
                            "dense_rank": None,
                            "bm25_rank": None,
                            "graph_rank": None,
                            "dense_score": None,
                            "bm25_score": None,
                            "graph_indegree": indegs.get(ch.id, 0),
                        }
                    )
            for item in results:
                if item["chunk"]["file"] not in matched_set:
                    boosted_results.append(item)
            results = boosted_results[: max(k, len(in_file_chunks) if len(in_file_chunks) <= k else k)]
            for idx, item in enumerate(results, start=1):
                item["rank"] = idx
                cid = item["chunk"]["id"]
                c_obj = bundle.code_graph.chunks_by_id.get(cid)
                if c_obj:
                    boosted_chunks.append(c_obj)
            if boosted_chunks:
                retrieved_chunks = boosted_chunks

    # If collection-listing chunks were matched (e.g., "give me all the react codes"), include them
    if col_chunks and route in {"hybrid_rrf", "dense_faiss", "bm25_lexical"}:
        indegs = bundle.code_graph.chunk_indegrees()
        seen_ids = {c.id for c in col_chunks}
        merged_results: list[dict[str, Any]] = []
        for idx, ch in enumerate(col_chunks, start=1):
            merged_results.append(
                {
                    "chunk": ch.to_dict(),
                    "rrf_score": 1.0,
                    "rank": idx,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "graph_rank": None,
                    "dense_score": None,
                    "bm25_score": None,
                    "graph_indegree": indegs.get(ch.id, 0),
                }
            )
        for item in results:
            if item["chunk"]["id"] not in seen_ids:
                merged_results.append(item)
        results = merged_results[: max(k, len(col_chunks))]
        for idx, item in enumerate(results, start=1):
            item["rank"] = idx
        merged_chunks = list(col_chunks)
        for ch in retrieved_chunks:
            if ch.id not in seen_ids:
                merged_chunks.append(ch)
                seen_ids.add(ch.id)
        retrieved_chunks = merged_chunks

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "route": route,
        "latency_ms": latency_ms,
        "results": results,
        "chunks": retrieved_chunks,
        "graph_result": graph_result,
        "agent_result": agent_result,
        "extra_context": extra_context,
    }


def run_selftest(bundle: RepoBundle) -> dict[str, Any]:
    """Run all 9 verification checks against the active indexed repository."""
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str, elapsed_ms: float) -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "detail": detail,
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    # 1. Chunker produced N > 0 chunks
    t0 = time.perf_counter()
    n_chunks = len(bundle.chunks)
    record("Chunker produced chunks", n_chunks > 0, f"{n_chunks} chunks across {len(bundle.files)} files", (time.perf_counter() - t0) * 1000)

    # 2. FAISS returns top-k
    t0 = time.perf_counter()
    k = min(5, max(1, n_chunks))
    dhits = bundle.dense_index.search("request routing and error handling", bundle.embedder, k=k)
    record("FAISS dense top-k", len(dhits) > 0, f"Returned {len(dhits)} dense hit(s)", (time.perf_counter() - t0) * 1000)

    # 3. BM25 returns top-k
    t0 = time.perf_counter()
    sample_tok = bundle.chunks[0].name if bundle.chunks else "init"
    bhits = bundle.bm25_index.search(sample_tok, k=k)
    record("BM25 lexical top-k", len(bhits) > 0, f"Query '{sample_tok}' -> {len(bhits)} hit(s)", (time.perf_counter() - t0) * 1000)

    # 4. Graph has CALLS edges
    t0 = time.perf_counter()
    calls_count = bundle.code_graph.stats()["edge_types"].get("CALLS", 0)
    record("Graph CALLS edges", calls_count > 0, f"{calls_count} CALLS edge(s)", (time.perf_counter() - t0) * 1000)

    # 5. Blast radius works on most-called symbol
    t0 = time.perf_counter()
    most_called = bundle.code_graph.most_called_symbol()
    br_ok = False
    br_detail = "No symbol found"
    if most_called:
        br = bundle.code_graph.blast_radius(most_called, max_depth=5)
        br_ok = br.get("found", False) and br.get("impacted_count", 0) >= 1
        br_detail = f"{br.get('target', {}).get('qualified_name', most_called)}: {br.get('impacted_count', 0)} impacted"
    record("Blast radius (most-called symbol)", br_ok, br_detail, (time.perf_counter() - t0) * 1000)

    # 6. Shortest path works between two connected symbols
    t0 = time.perf_counter()
    sp_ok = False
    sp_detail = "No connected symbol pair found"
    for u, v, d in bundle.code_graph.graph.edges(data=True):
        if d.get("type") == "CALLS":
            uk = bundle.code_graph.graph.nodes[u].get("kind")
            vk = bundle.code_graph.graph.nodes[v].get("kind")
            if uk in {"function", "method"} and vk in {"function", "method"} and u != v:
                sp = bundle.code_graph.shortest_call_path(u, v)
                if sp.get("found"):
                    sp_ok = True
                    sp_detail = f"{sp['source']['qualified_name']} -> {sp['target']['qualified_name']} ({sp['hops']} hop)"
                    break
    record("Shortest call path", sp_ok, sp_detail, (time.perf_counter() - t0) * 1000)

    # 7. Router sends each Table IV example to the correct route
    t0 = time.perf_counter()
    table_iv_syms = bundle.known_symbols() | {
        "TokenService", "verify_token", "revoked_tokens", "TokenService.revoked_tokens",
        "DatabasePool", "acquire", "DatabasePool.acquire",
    }
    cases = [
        ("Investigate how verify_token is authenticated and trace all callers", "react_agent"),
        ("Show blast radius if DatabasePool.acquire is modified", "graph_traversal"),
        ("TokenService.revoked_tokens", "bm25_lexical"),
        ("How does the system prevent replay attacks?", "dense_faiss"),
        ("How is token expiration verified in the database pool?", "hybrid_rrf"),
    ]
    mismatches = []
    for q_ex, expected in cases:
        got = route_query(q_ex, table_iv_syms).route
        if got != expected:
            mismatches.append(f"{q_ex!r} -> {got} (expected {expected})")
    record(
        "Router Table IV accuracy",
        len(mismatches) == 0,
        "5/5 routes matched" if not mismatches else "; ".join(mismatches),
        (time.perf_counter() - t0) * 1000,
    )

    # 8. Auditor flags an injected fake citation
    t0 = time.perf_counter()
    ref_chunks = bundle.chunks[:2]
    valid_cite = ref_chunks[0].citation if ref_chunks else "[app.py:1-5]"
    fake_answer = f"Real reference {valid_cite} and fake claim [__hallucinated_fake__.py:999-1020]."
    rep = audit_citations(fake_answer, ref_chunks)
    aud_ok = rep.hallucinated == 1 and not rep.all_verified
    record(
        "Auditor flags fake citation",
        aud_ok,
        f"verified={rep.verified}/{rep.total}, hallucinated={rep.hallucinated}",
        (time.perf_counter() - t0) * 1000,
    )

    # 9. ReAct completes within budget
    t0 = time.perf_counter()
    target_sym = (
        bundle.code_graph.graph.nodes[most_called].get("qualified_name", "")
        if most_called and most_called in bundle.code_graph.graph
        else (bundle.chunks[0].name if bundle.chunks else "main")
    )
    ares = run_react_agent(
        f"Investigate {target_sym} and trace its callers",
        bundle.toolbox,
        max_steps=6,
        engine="deterministic",
    )
    react_ok = len(ares.steps) >= 1 and len(ares.steps) <= 6 and bool(ares.answer)
    record(
        "ReAct completes within budget",
        react_ok,
        f"{len(ares.steps)}/6 steps ({ares.engine})",
        (time.perf_counter() - t0) * 1000,
    )

    passed_all = all(c["passed"] for c in checks)
    return {
        "passed": passed_all,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_count": len(checks),
        "repo": bundle.repo_name,
        "checks": checks,
    }


def make_handler(manager: RepoManager, static_root: Path = PROJECT_ROOT):
    """Create a RequestHandler class bound to a RepoManager."""

    class RepoVeraHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Quiet clean stdout logging
            pass

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, status: int, message: str) -> None:
            self._send_json(status, {"error": message, "status": status})

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
                return data
            except Exception as exc:
                raise ValueError(f"Invalid JSON body: {exc}") from exc

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    index_file = static_root / "index.html"
                    if not index_file.exists():
                        self._send_error_json(404, "index.html not found")
                        return
                    data = index_file.read_bytes()
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path == "/docs/RepoVera_paper.pdf":
                    pdf_file = static_root / "docs" / "RepoVera_paper.pdf"
                    if not pdf_file.exists():
                        self._send_error_json(404, "Paper PDF not found")
                        return
                    data = pdf_file.read_bytes()
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "application/pdf")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path.startswith("/assets/"):
                    rel_asset = path[len("/assets/"):].lstrip("/")
                    assets_root = (static_root / "assets").resolve()
                    target_asset = (assets_root / rel_asset).resolve()
                    if (
                        not rel_asset
                        or (assets_root not in target_asset.parents)
                        or not target_asset.is_file()
                    ):
                        self._send_error_json(404, "Asset not found")
                        return
                    ext = target_asset.suffix.lower()
                    ctype = {
                        ".jpg": "image/jpeg",
                        ".jpeg": "image/jpeg",
                        ".png": "image/png",
                        ".webp": "image/webp",
                        ".svg": "image/svg+xml",
                    }.get(ext, "application/octet-stream")
                    data = target_asset.read_bytes()
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path == "/api/index-progress":
                    wants_sse = (
                        "text/event-stream" in (self.headers.get("Accept") or "")
                        or qs.get("stream", [""])[0] == "1"
                    )
                    if not wants_sse:
                        self._send_json(200, manager.progress)
                        return
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    last_payload = ""
                    for _ in range(300):
                        snap = dict(manager.progress)
                        encoded = json.dumps(snap)
                        if encoded != last_payload:
                            msg = f"data: {encoded}\n\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                            last_payload = encoded
                        if snap.get("done"):
                            break
                        time.sleep(0.25)
                    return

                if path == "/api/status":
                    b = manager.active
                    llm_ready = bool(os.getenv("GEMINI_API_KEY", "").strip())
                    if b is None:
                        self._send_json(
                            200,
                            {
                                "ready": False,
                                "progress": manager.progress,
                                "embedder": manager.embedder.name,
                                "llm_available": llm_ready,
                                "cached_repos": manager.list_cached_repos(),
                            },
                        )
                        return
                    self._send_json(
                        200,
                        {
                            "ready": True,
                            "repo_name": b.repo_name,
                            "source": b.source,
                            "branch": b.branch,
                            "commit": b.commit,
                            "cache_key": b.cache_key,
                            "from_cache": b.from_cache,
                            "file_count": len(b.files),
                            "files": b.files,
                            "chunk_count": len(b.chunks),
                            "graph_stats": b.code_graph.stats(),
                            "embedder": b.embedder.name,
                            "llm_available": llm_ready,
                            "warnings": b.warnings,
                            "example_questions": b.example_questions(),
                            "cached_repos": manager.list_cached_repos(),
                            "progress": manager.progress,
                        },
                    )
                    return

                # Endpoints below require an active indexed repo
                b = manager.active
                if b is None:
                    self._send_error_json(409, "No repository indexed yet. POST /api/clone-repo first.")
                    return

                if path == "/api/chunks":
                    file_filter = qs.get("file", [""])[0].strip()
                    q_filter = qs.get("q", [""])[0].strip().lower()
                    offset = max(0, int(qs.get("offset", ["0"])[0] or 0))
                    limit = min(500, max(1, int(qs.get("limit", ["100"])[0] or 100)))
                    items = b.chunks
                    if file_filter:
                        items = [c for c in items if c.file == file_filter]
                    if q_filter:
                        items = [
                            c for c in items
                            if q_filter in c.qualified_name.lower() or q_filter in c.file.lower()
                        ]
                    total = len(items)
                    sliced = [c.to_dict() for c in items[offset : offset + limit]]
                    self._send_json(200, {"total": total, "offset": offset, "limit": limit, "chunks": sliced})
                    return

                if path == "/api/graph":
                    max_nodes = min(600, max(50, int(qs.get("max_nodes", ["300"])[0] or 300)))
                    self._send_json(200, b.code_graph.to_payload(max_nodes=max_nodes))
                    return

                if path == "/api/blast-radius":
                    symbol = qs.get("symbol", [""])[0].strip()
                    if not symbol:
                        self._send_error_json(400, "Missing required query parameter: symbol")
                        return
                    depth = min(8, max(1, int(qs.get("depth", ["5"])[0] or 5)))
                    br = b.code_graph.blast_radius(symbol, max_depth=depth)
                    if br.get("found"):
                        rec = recommend_similar_changes(
                            br["target"]["qualified_name"],
                            b.chunks,
                            b.dense_index,
                            b.embedder,
                            b.code_graph,
                            k=6,
                        )
                        br["recommendations"] = rec["recommendations"]
                    self._send_json(200, br)
                    return

                if path == "/api/recommend-changes":
                    symbol = qs.get("symbol", [""])[0].strip()
                    if not symbol:
                        self._send_error_json(400, "Missing required query parameter: symbol")
                        return
                    k_rec = min(15, max(1, int(qs.get("k", ["6"])[0] or 6)))
                    self._send_json(
                        200,
                        recommend_similar_changes(
                            symbol, b.chunks, b.dense_index, b.embedder, b.code_graph, k=k_rec
                        ),
                    )
                    return

                if path == "/api/insights":
                    self._send_json(200, compute_repo_insights(b.chunks, b.files, b.code_graph))
                    return

                if path == "/api/symbols":
                    q_sym = qs.get("q", [""])[0].strip().lower()
                    kind_f = qs.get("kind", [""])[0].strip().lower()
                    limit_s = min(300, max(1, int(qs.get("limit", ["120"])[0] or 120)))
                    indegs = b.code_graph.chunk_indegrees()
                    items = []
                    for ch in b.chunks:
                        if ch.type == "block":
                            continue
                        if kind_f and ch.type.lower() != kind_f:
                            continue
                        if q_sym and (
                            q_sym not in ch.qualified_name.lower() and q_sym not in ch.file.lower()
                        ):
                            continue
                        items.append(
                            {
                                "symbol": ch.qualified_name,
                                "kind": ch.type,
                                "file": ch.file,
                                "start_line": ch.start_line,
                                "end_line": ch.end_line,
                                "citation": ch.citation,
                                "language": ch.language,
                                "in_degree": indegs.get(ch.id, 0),
                            }
                        )
                    items.sort(key=lambda x: (-x["in_degree"], x["symbol"].lower()))
                    self._send_json(200, {"total": len(items), "symbols": items[:limit_s]})
                    return

                if path == "/api/shortest-path":
                    src = qs.get("source", [""])[0].strip()
                    dst = qs.get("target", [""])[0].strip()
                    if not src or not dst:
                        self._send_error_json(400, "Missing required query parameters: source and target")
                        return
                    self._send_json(200, b.code_graph.shortest_call_path(src, dst))
                    return

                if path == "/api/file":
                    rel_path = qs.get("path", [""])[0].strip()
                    if not rel_path:
                        self._send_error_json(400, "Missing required query parameter: path")
                        return
                    rel_clean = rel_path.replace("\\", "/").lstrip("/")
                    full_path = (b.scan_dir / rel_clean).resolve()
                    try:
                        full_path.relative_to(b.scan_dir.resolve())
                    except ValueError:
                        self._send_error_json(403, "Invalid file path outside repository root")
                        return
                    if not full_path.exists() or not full_path.is_file():
                        self._send_error_json(404, f"File not found: {rel_clean}")
                        return
                    content = full_path.read_text(encoding="utf-8", errors="replace")
                    lines = content.splitlines()
                    s_hl = qs.get("start", [None])[0]
                    e_hl = qs.get("end", [None])[0]
                    self._send_json(
                        200,
                        {
                            "path": rel_clean,
                            "total_lines": len(lines),
                            "content": content,
                            "lines": lines,
                            "highlight_start": int(s_hl) if s_hl else None,
                            "highlight_end": int(e_hl) if e_hl else None,
                        },
                    )
                    return

                if path == "/api/selftest":
                    self._send_json(200, run_selftest(b))
                    return

                self._send_error_json(404, f"Unknown endpoint: {path}")
            except ValueError as exc:
                self._send_error_json(400, str(exc))
            except Exception as exc:
                self._send_error_json(500, f"Internal server error: {exc}")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()

                if path == "/api/clone-repo":
                    target = str(body.get("url") or body.get("path") or "").strip()
                    branch = str(body.get("branch") or "").strip() or None
                    use_cache = bool(body.get("use_cache", True))
                    sync = bool(body.get("sync", False))
                    if not target:
                        self._send_error_json(400, "Missing 'url' or 'path' in request body")
                        return

                    if sync:
                        try:
                            bundle = manager.index_repository(target, branch=branch, use_cache=use_cache)
                            self._send_json(
                                200,
                                {
                                    "started": True,
                                    "done": True,
                                    "repo_name": bundle.repo_name,
                                    "chunk_count": len(bundle.chunks),
                                    "from_cache": bundle.from_cache,
                                    "warnings": bundle.warnings,
                                },
                            )
                        except RepoIngestionError as exc:
                            self._send_error_json(400, str(exc))
                        return

                    manager.start_background_index(target, branch=branch, use_cache=use_cache)
                    self._send_json(202, {"started": True, "done": False, "target": target})
                    return

                b = manager.active
                if b is None:
                    self._send_error_json(409, "No repository indexed yet. POST /api/clone-repo first.")
                    return

                if path == "/api/search":
                    query = str(body.get("query") or "").strip()
                    if not query:
                        self._send_error_json(400, "Missing 'query' in request body")
                        return
                    mode = str(body.get("mode") or "auto").strip()
                    k = min(25, max(1, int(body.get("k") or 8)))

                    decision = route_query(query, b.known_symbols(), forced_mode=mode)
                    exec_res = _execute_search_route(b, query, decision.route, k=k)
                    self._send_json(
                        200,
                        {
                            "query": query,
                            "mode_requested": mode,
                            "route": decision.route,
                            "route_reason": decision.reason,
                            "forced": decision.forced,
                            "latency_ms": exec_res["latency_ms"],
                            "results": exec_res["results"],
                            "graph_result": exec_res["graph_result"],
                            "agent_result": exec_res["agent_result"],
                        },
                    )
                    return

                if path == "/api/synthesize":
                    query = str(body.get("query") or "").strip()
                    if not query:
                        self._send_error_json(400, "Missing 'query' in request body")
                        return
                    mode = str(body.get("mode") or "auto").strip()
                    k = min(25, max(1, int(body.get("k") or 8)))
                    use_llm = body.get("use_llm")

                    t0 = time.perf_counter()
                    decision = route_query(query, b.known_symbols(), forced_mode=mode)
                    exec_res = _execute_search_route(b, query, decision.route, k=k)
                    chunks: list[CodeChunk] = list(exec_res["chunks"])
                    extra_ctx = exec_res["extra_context"]

                    # Attach similar-change recommendations when relevant
                    q_low = query.lower()
                    recommendations: list[dict[str, Any]] = []
                    wants_recs = (
                        decision.route == "graph_traversal"
                        or any(w in q_low for w in ("similar change", "recommend", "what else", "parallel change", "modified", "if ", "changes"))
                    )
                    if wants_recs:
                        syms = _find_mentioned_symbols(query, b.toolbox)
                        rec_target = syms[0] if syms else (chunks[0].qualified_name if chunks else query)
                        rec_res = recommend_similar_changes(
                            rec_target, b.chunks, b.dense_index, b.embedder, b.code_graph, k=5
                        )
                        recommendations = rec_res["recommendations"]
                        if recommendations and any(w in q_low for w in ("similar", "recommend", "parallel", "what else")):
                            rec_lines = ["Recommended similar changes to review together:"]
                            for rc in recommendations[:4]:
                                rsn = "; ".join(rc["reasons"])
                                rec_lines.append(f"- `{rc['symbol']}` ({rsn}) {rc['citation']}")
                                c_obj = b.code_graph.chunks_by_id.get(rc["chunk"]["id"])
                                if c_obj and c_obj.id not in {c.id for c in chunks}:
                                    chunks.append(c_obj)
                            extra_ctx = (extra_ctx + "\n\n" + "\n".join(rec_lines)).strip()

                    if decision.route == "react_agent" and exec_res["agent_result"]:
                        ares = exec_res["agent_result"]
                        if use_llm is False or not os.getenv("GEMINI_API_KEY", "").strip():
                            ans = ares["answer"]
                            rep = audit_citations(ans, chunks)
                            synth_dict = {
                                "answer": ans,
                                "audit": rep.to_dict(),
                                "engine": ares["engine"],
                                "repaired": False,
                            }
                        else:
                            sres = synthesize_answer(
                                query,
                                chunks,
                                extra_context=ares["answer"],
                                use_llm=use_llm,
                            )
                            synth_dict = sres.to_dict()
                    else:
                        sres = synthesize_answer(
                            query,
                            chunks,
                            extra_context=extra_ctx,
                            use_llm=use_llm,
                        )
                        synth_dict = sres.to_dict()

                    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    self._send_json(
                        200,
                        {
                            "query": query,
                            "route": decision.route,
                            "route_reason": decision.reason,
                            "forced": decision.forced,
                            "latency_ms": total_ms,
                            "retrieval_latency_ms": exec_res["latency_ms"],
                            "answer": synth_dict["answer"],
                            "audit": synth_dict["audit"],
                            "synth_engine": synth_dict["engine"],
                            "repaired": synth_dict["repaired"],
                            "results": exec_res["results"],
                            "graph_result": exec_res["graph_result"],
                            "agent_result": exec_res["agent_result"],
                            "recommendations": recommendations,
                        },
                    )
                    return

                if path == "/api/recommend-changes":
                    target = str(body.get("symbol") or body.get("query") or "").strip()
                    if not target:
                        self._send_error_json(400, "Missing 'symbol' or 'query' in request body")
                        return
                    k_rec = min(15, max(1, int(body.get("k") or 6)))
                    self._send_json(
                        200,
                        recommend_similar_changes(
                            target, b.chunks, b.dense_index, b.embedder, b.code_graph, k=k_rec
                        ),
                    )
                    return

                if path == "/api/audit":
                    answer_txt = str(body.get("answer") or "")
                    chunk_ids = body.get("chunk_ids") or []
                    ref_chunks = [
                        b.code_graph.chunks_by_id[cid]
                        for cid in chunk_ids
                        if cid in b.code_graph.chunks_by_id
                    ] or b.chunks[:8]
                    rep = audit_citations(answer_txt, ref_chunks)
                    self._send_json(200, rep.to_dict())
                    return

                if path == "/api/compare":
                    query = str(body.get("query") or "").strip()
                    if not query:
                        self._send_error_json(400, "Missing 'query' in request body")
                        return
                    k = min(15, max(1, int(body.get("k") or 6)))
                    routes = ["hybrid_rrf", "dense_faiss", "bm25_lexical", "graph_traversal", "react_agent"]
                    comparison: list[dict[str, Any]] = []
                    for r in routes:
                        exec_res = _execute_search_route(b, query, r, k=k)
                        comparison.append(
                            {
                                "route": r,
                                "latency_ms": exec_res["latency_ms"],
                                "count": len(exec_res["results"]),
                                "results": exec_res["results"],
                                "graph_result": exec_res["graph_result"],
                                "agent_result": exec_res["agent_result"],
                            }
                        )
                    auto_dec = route_query(query, b.known_symbols())
                    cite_counts: dict[str, int] = {}
                    for r_obj in comparison:
                        seen_in_route: set[str] = set()
                        for hit in r_obj["results"]:
                            c = hit["chunk"]["citation"]
                            if c not in seen_in_route:
                                seen_in_route.add(c)
                                cite_counts[c] = cite_counts.get(c, 0) + 1
                    consensus = [
                        {"citation": c, "route_count": cnt}
                        for c, cnt in sorted(cite_counts.items(), key=lambda x: -x[1])
                        if cnt >= 2
                    ][:6]
                    self._send_json(
                        200,
                        {
                            "query": query,
                            "auto_route": auto_dec.route,
                            "auto_reason": auto_dec.reason,
                            "routes": comparison,
                            "consensus": consensus,
                        },
                    )
                    return

                self._send_error_json(404, f"Unknown endpoint: {path}")
            except RuntimeError as exc:
                self._send_error_json(409, str(exc))
            except ValueError as exc:
                self._send_error_json(400, str(exc))
            except Exception as exc:
                self._send_error_json(500, f"Internal server error: {exc}")

    return RepoVeraHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    embedder_kind: Optional[str] = None,
    preload_default: bool = True,
) -> tuple[ThreadingHTTPServer, RepoManager]:
    manager = RepoManager(cache_dir=cache_dir, embedder_kind=embedder_kind)
    if preload_default:
        manager.ensure_default_loaded()
    handler = make_handler(manager)
    server = ThreadingHTTPServer((host, port), handler)
    return server, manager


def main() -> None:
    preferred_port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    candidates = list(dict.fromkeys([preferred_port, 8080, 8001, 8002, 8081]))
    server: Optional[ThreadingHTTPServer] = None
    manager: Optional[RepoManager] = None
    bound_port = preferred_port
    for cand_port in candidates:
        try:
            server, manager = create_server(host=host, port=cand_port, preload_default=True)
            bound_port = cand_port
            break
        except OSError:
            continue
    if server is None or manager is None:
        raise RuntimeError(f"Could not bind RepoVera server to any candidate port: {candidates}")
    active_name = manager.active.repo_name if manager.active else "none"
    print(f"RepoVera server listening on http://{host}:{bound_port} (active repo: {active_name}, embedder: {manager.embedder.name})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down RepoVera server.")
        server.shutdown()


if __name__ == "__main__":
    main()
