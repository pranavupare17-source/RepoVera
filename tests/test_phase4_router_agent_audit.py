"""Phase 4 tests: query router (Table IV), ReAct agent, synthesiser, citation auditor."""

from pathlib import Path
import pytest

from repovera.ingest import ingest_repository
from repovera.chunker import chunk_repository
from repovera.embedder import MockEmbedder
from repovera.dense import DenseIndex
from repovera.graph import CodeGraph
from repovera.tools import RepoToolbox
from repovera.router import route_query
from repovera.agent import run_react_agent
from repovera.auditor import audit_citations
from repovera.synth import synthesize_answer


SAMPLE_REPO = Path(__file__).parent / "sample_repo"


def _setup():
    res = ingest_repository(str(SAMPLE_REPO))
    chunks = chunk_repository(res.scan_dir, res.files)
    emb = MockEmbedder()
    dense = DenseIndex.build(chunks, emb)
    cg = CodeGraph.build(res.scan_dir, res.files, chunks)
    tb = RepoToolbox(chunks=chunks, dense_index=dense, embedder=emb, code_graph=cg)
    known = set(cg.repo_symbols.keys()) | set(cg.repo_qualified.keys())
    return chunks, cg, tb, known


def test_router_table_iv_examples():
    _, _, _, known = _setup()

    r1 = route_query("Investigate how verify_token is authenticated and trace all callers", known)
    assert r1.route == "react_agent" and r1.reason

    r2 = route_query("Show blast radius if DatabasePool.acquire is modified", known)
    assert r2.route == "graph_traversal" and r2.reason

    r3 = route_query("TokenService.revoked_tokens", known)
    assert r3.route == "bm25_lexical" and r3.reason

    r4 = route_query("How does the system prevent replay attacks?", known)
    assert r4.route == "dense_faiss" and r4.reason

    r5 = route_query("How is token expiration verified in the database pool?", known)
    assert r5.route == "hybrid_rrf" and r5.reason

    # Forced override
    rf = route_query("How does the system prevent replay attacks?", known, forced_mode="bm25_lexical")
    assert rf.route == "bm25_lexical" and rf.forced is True

    with pytest.raises(ValueError):
        route_query("anything", known, forced_mode="invalid_mode")


def test_react_agent_deterministic_and_budget():
    _, _, tb, _ = _setup()

    res = run_react_agent(
        "Investigate how verify_token is authenticated and trace all callers",
        tb,
        max_steps=6,
        engine="deterministic",
    )
    assert res.engine == "deterministic"
    assert len(res.steps) >= 2
    assert any(s.action == "view_symbol" for s in res.steps)
    assert any(s.action == "get_callers" for s in res.steps)
    assert res.observed_chunks
    audit = audit_citations(res.answer, res.observed_chunks)
    assert audit.total >= 1
    assert audit.all_verified is True
    assert audit.faithfulness_pct == 100.0

    # Budget exhaustion check
    tight = run_react_agent(
        "Investigate how verify_token is authenticated and trace all callers",
        tb,
        max_steps=1,
        engine="deterministic",
    )
    assert len(tight.steps) == 1
    assert tight.budget_exhausted is True
    assert tight.answer


def test_auditor_verifies_and_flags_fake_citations():
    chunks, _, _, _ = _setup()
    vt = next(c for c in chunks if c.qualified_name == "TokenService.verify_token")

    # Verified with normalized ./ or backslash path and overlapping line interval
    good_ans = f"Token verification checks signature [./{vt.file}:{vt.start_line}-{vt.start_line + 2}]."
    good_rep = audit_citations(good_ans, [vt])
    assert good_rep.total == 1
    assert good_rep.verified == 1
    assert good_rep.hallucinated == 0
    assert good_rep.faithfulness_pct == 100.0
    assert good_rep.all_verified is True

    # Injected fake citation must be flagged
    mixed_ans = (
        f"Valid claim {vt.citation} and hallucinated claim [fake_module.py:10-25] "
        f"and wrong line [{vt.file}:900-950]."
    )
    bad_rep = audit_citations(mixed_ans, [vt])
    assert bad_rep.total == 3
    assert bad_rep.verified == 1
    assert bad_rep.hallucinated == 2
    assert bad_rep.all_verified is False
    assert abs(bad_rep.faithfulness_pct - 33.3333) < 0.1


def test_extractive_synthesis():
    chunks, _, _, _ = _setup()
    vt_chunks = [c for c in chunks if "token" in c.name.lower()]
    res = synthesize_answer("How does verify_token work?", vt_chunks, use_llm=False)
    assert res.engine == "extractive"
    assert res.audit.total >= 1
    assert res.audit.all_verified is True
    assert res.audit.faithfulness_pct == 100.0
