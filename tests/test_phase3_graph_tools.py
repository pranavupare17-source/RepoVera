"""Phase 3 tests: dependency graph, call resolution, blast radius, and 6 agent tools."""

from pathlib import Path

from repovera.ingest import ingest_repository
from repovera.chunker import chunk_repository
from repovera.embedder import MockEmbedder
from repovera.dense import DenseIndex
from repovera.graph import CodeGraph
from repovera.tools import RepoToolbox


SAMPLE_REPO = Path(__file__).parent / "sample_repo"


def _build_toolbox():
    res = ingest_repository(str(SAMPLE_REPO))
    chunks = chunk_repository(res.scan_dir, res.files)
    emb = MockEmbedder()
    dense = DenseIndex.build(chunks, emb)
    cg = CodeGraph.build(res.scan_dir, res.files, chunks)
    return cg, RepoToolbox(chunks=chunks, dense_index=dense, embedder=emb, code_graph=cg)


def test_sample_repo_call_and_inheritance_graph(tmp_path: Path):
    cg, _ = _build_toolbox()
    st = cg.stats()
    assert st["edge_types"].get("CALLS", 0) >= 8
    assert st["edge_types"].get("INHERITS", 0) >= 1
    assert st["edge_types"].get("IMPORTS", 0) >= 3
    assert st["edge_types"].get("CONTAINS", 0) >= 10
    assert st["node_types"].get("external", 0) >= 1  # ext:: nodes present

    # Verify Fig. 3 call chains
    callees_vc = cg.get_callees("OrderService.validate_checkout")
    callee_qnames = {c["qualified_name"] for c in callees_vc["callees"]}
    assert "TokenService.verify_token" in callee_qnames
    assert "OrderService.process_order" in callee_qnames

    callees_po = cg.get_callees("OrderService.process_order")
    po_qnames = {c["qualified_name"] for c in callees_po["callees"]}
    assert {"calculate_processing_fee", "StripeGateway.charge", "execute_query_with_retry"}.issubset(po_qnames)

    callees_co = cg.get_callees("OrderService.cancel_order")
    co_qnames = {c["qualified_name"] for c in callees_co["callees"]}
    assert {"execute_query_with_retry", "StripeGateway.refund"}.issubset(co_qnames)

    # Save / load round-trip
    cg.save(tmp_path)
    loaded = CodeGraph.load(tmp_path, list(cg.chunks_by_id.values()))
    assert loaded.stats()["nodes"] == cg.stats()["nodes"]
    assert loaded.stats()["edges"] == cg.stats()["edges"]


def test_blast_radius_and_shortest_path():
    cg, _ = _build_toolbox()
    br = cg.blast_radius("DatabasePool.acquire", max_depth=5)
    assert br["found"] is True
    assert br["impacted_count"] >= 4
    tier1_names = {entry["node"]["qualified_name"] for entry in br["tiers"].get(1, [])}
    assert "execute_query_with_retry" in tier1_names

    all_impacted_names = {
        entry["node"]["qualified_name"]
        for entries in br["tiers"].values()
        for entry in entries
    }
    assert "OrderService.process_order" in all_impacted_names
    assert "OrderService.validate_checkout" in all_impacted_names

    sp = cg.shortest_call_path("OrderService.validate_checkout", "DatabasePool.acquire")
    assert sp["found"] is True
    path_names = [n["qualified_name"] for n in sp["path"]]
    assert path_names[0] == "OrderService.validate_checkout"
    assert path_names[-1] == "DatabasePool.acquire"
    assert "execute_query_with_retry" in path_names


def test_all_six_agent_tools():
    _, tb = _build_toolbox()
    assert len(tb.registry) == 6

    r1 = tb.registry["code_search"]("verify token signature")
    assert r1["ok"] and r1["citations"]

    r2 = tb.registry["view_symbol"]("TokenService.verify_token")
    assert r2["ok"] and "[auth.py:" in r2["citations"][0]
    assert "Validates token signature" in r2["summary"]

    r3 = tb.registry["get_callers"]("TokenService.verify_token")
    assert r3["ok"] and any(c["qualified_name"] == "OrderService.validate_checkout" for c in r3["callers"])

    r4 = tb.registry["get_callees"]("OrderService.cancel_order")
    assert r4["ok"] and any(c["qualified_name"] == "StripeGateway.refund" for c in r4["callees"])

    r5 = tb.registry["find_call_path"]("OrderService.validate_checkout", "StripeGateway.charge")
    assert r5["ok"] and r5["hops"] >= 2

    r6 = tb.registry["get_blast_radius"]("DatabasePool.acquire")
    assert r6["ok"] and r6["impacted_count"] >= 4
