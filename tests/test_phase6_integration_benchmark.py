"""Phase 6 tests: integration over cached bottlepy/bottle and per-query latency benchmark."""

import time
from pathlib import Path
import pytest

from repovera.server import RepoManager, DEFAULT_CACHE_DIR, _execute_search_route, run_selftest
from repovera.synth import synthesize_answer
from repovera.router import route_query
from repovera.ingest import ingest_repository
from repovera.chunker import chunk_repository
from repovera.embedder import MockEmbedder
from repovera.dense import DenseIndex
from repovera.bm25 import BM25Index
from repovera.graph import CodeGraph


SAMPLE_REPO = Path(__file__).parent / "sample_repo"


def test_bottle_integration_all_six_modes():
    mgr = RepoManager(cache_dir=DEFAULT_CACHE_DIR, embedder_kind="local")
    # Loads instantly from pre-indexed data/cache if present
    bundle = mgr._try_load_from_cache("https://github.com/bottlepy/bottle")
    if bundle is None:
        pytest.skip("bottlepy/bottle not yet cached in data/cache")

    assert len(bundle.chunks) >= 50
    assert bundle.code_graph.stats()["edge_types"].get("CALLS", 0) > 0

    queries_by_mode = {
        "auto": "How does Bottle route HTTP requests and handle HTTPError?",
        "hybrid_rrf": "How does Bottle parse query parameters and cookies?",
        "dense_faiss": "How does template rendering work in Bottle?",
        "bm25_lexical": "Route.call",
        "graph_traversal": "Show blast radius if Bottle.route is modified",
        "react_agent": "Investigate how Bottle.match works and trace callers",
    }

    for mode, q in queries_by_mode.items():
        dec = route_query(q, bundle.known_symbols(), forced_mode=mode)
        res = _execute_search_route(bundle, q, dec.route, k=6)
        assert res["results"], f"Expected non-empty results for mode={mode}"
        syn = synthesize_answer(q, res["chunks"], extra_context=res["extra_context"], use_llm=False)
        assert syn.audit.all_verified is True

    st = run_selftest(bundle)
    assert st["passed"] is True, f"Selftest failed on bottle: {st}"


def test_latency_benchmark_table():
    res = ingest_repository(str(SAMPLE_REPO))
    chunks = chunk_repository(res.scan_dir, res.files)
    emb = MockEmbedder()
    dense = DenseIndex.build(chunks, emb)
    bm25 = BM25Index(chunks)
    cg = CodeGraph.build(res.scan_dir, res.files, chunks)

    queries = [
        "How does the system prevent replay attacks?",
        "TokenService.verify_token",
        "DatabasePool.acquire",
        "OrderService.validate_checkout",
        "calculate_processing_fee",
    ]

    # Warm up
    dense.search(queries[0], emb, k=5)
    bm25.search(queries[0], k=5)
    cg.blast_radius("DatabasePool.acquire", max_depth=5)

    n_iters = 25
    t0 = time.perf_counter()
    for i in range(n_iters):
        dense.search(queries[i % len(queries)], emb, k=5)
    dense_ms = ((time.perf_counter() - t0) / n_iters) * 1000.0

    t0 = time.perf_counter()
    for i in range(n_iters):
        bm25.search(queries[i % len(queries)], k=5)
    bm25_ms = ((time.perf_counter() - t0) / n_iters) * 1000.0

    t0 = time.perf_counter()
    for _ in range(n_iters):
        cg.blast_radius("DatabasePool.acquire", max_depth=5)
    graph_ms = ((time.perf_counter() - t0) / n_iters) * 1000.0

    print("\n=== RepoVera Retrieval Latency Benchmark (Offline MockEmbedder, 4-file ref repo) ===")
    print(f"{'Channel':<22} | {'Avg Latency (ms)':>16} | {'Paper Target':>14}")
    print("-" * 58)
    print(f"{'Dense (FAISS FlatIP)':<22} | {dense_ms:>16.4f} | {'< 5 ms':>14}")
    print(f"{'BM25 Lexical':<22} | {bm25_ms:>16.4f} | {'< 10 ms':>14}")
    print(f"{'Graph Blast Radius':<22} | {graph_ms:>16.4f} | {'< 20 ms':>14}")

    assert dense_ms < 5.0
    assert bm25_ms < 10.0
    assert graph_ms < 20.0
