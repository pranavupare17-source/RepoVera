"""Tests for similar-change recommendations, repo insights, and live citation audit API."""

import io
import json
from email.message import Message
from pathlib import Path

from repovera.recommend import compute_repo_insights, recommend_similar_changes
from repovera.server import RepoManager, make_handler


SAMPLE_REPO = Path(__file__).parent / "sample_repo"


def _dispatch(handler_cls, method: str, path: str, body: dict | None = None):
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    wfile = io.BytesIO()
    h = handler_cls.__new__(handler_cls)
    h.rfile = io.BytesIO(raw_body)
    h.wfile = wfile
    h.requestline = f"{method} {path} HTTP/1.1"
    h.request_version = "HTTP/1.1"
    h.command = method
    h.path = path
    msg = Message()
    if body is not None:
        msg["Content-Length"] = str(len(raw_body))
        msg["Content-Type"] = "application/json"
    h.headers = msg
    h.client_address = ("127.0.0.1", 12345)
    h.server = type("Srv", (), {"server_name": "localhost", "server_port": 8000})()
    h.close_connection = True
    if method == "GET":
        h.do_GET()
    else:
        h.do_POST()
    raw_resp = wfile.getvalue().decode("utf-8", errors="replace")
    head, _, payload = raw_resp.partition("\r\n\r\n")
    status_code = int(head.splitlines()[0].split()[1])
    return status_code, json.loads(payload)


def test_recommend_similar_changes_and_insights(tmp_path: Path):
    mgr = RepoManager(cache_dir=tmp_path / "cache", embedder_kind="mock")
    bundle = mgr.index_repository(str(SAMPLE_REPO), use_cache=False)

    rec = recommend_similar_changes(
        "OrderService.process_order",
        bundle.chunks,
        bundle.dense_index,
        bundle.embedder,
        bundle.code_graph,
        k=5,
    )
    assert rec["target"]["symbol"] == "OrderService.process_order"
    rec_symbols = [r["symbol"] for r in rec["recommendations"]]
    assert "OrderService.cancel_order" in rec_symbols
    cancel_entry = next(r for r in rec["recommendations"] if r["symbol"] == "OrderService.cancel_order")
    assert any("OrderService" in rsn or "execute_query_with_retry" in rsn for rsn in cancel_entry["reasons"])

    ins = compute_repo_insights(bundle.chunks, bundle.files, bundle.code_graph)
    assert ins["file_count"] == 4
    assert ins["languages"][0]["language"] == "python"
    assert ins["top_hubs"]

    # REST API tests
    handler_cls = make_handler(mgr)
    code, g_rec = _dispatch(handler_cls, "GET", "/api/recommend-changes?symbol=StripeGateway.charge&k=4")
    assert code == 200
    assert any(r["symbol"] == "StripeGateway.refund" for r in g_rec["recommendations"])

    code, p_rec = _dispatch(handler_cls, "POST", "/api/recommend-changes", {"symbol": "OrderService.process_order", "k": 4})
    assert code == 200 and len(p_rec["recommendations"]) >= 2
    assert all(r.get("risk_level") in {"high", "medium", "low"} for r in p_rec["recommendations"])

    code, g_sym = _dispatch(handler_cls, "GET", "/api/symbols?q=Order&kind=method&limit=20")
    assert code == 200
    assert g_sym["total"] >= 1
    assert any("OrderService" in s["symbol"] for s in g_sym["symbols"])

    code, p_cmp = _dispatch(handler_cls, "POST", "/api/compare", {"query": "OrderService.process_order", "k": 5})
    assert code == 200
    assert "consensus" in p_cmp and isinstance(p_cmp["consensus"], list)

    code, g_ins = _dispatch(handler_cls, "GET", "/api/insights")
    assert code == 200 and g_ins["top_hubs"]

    code, g_br = _dispatch(handler_cls, "GET", "/api/blast-radius?symbol=DatabasePool.acquire")
    assert code == 200 and "recommendations" in g_br

    code, syn = _dispatch(
        handler_cls,
        "POST",
        "/api/synthesize",
        {"query": "Recommend similar changes if OrderService.process_order is modified"},
    )
    assert code == 200
    assert syn["recommendations"]
    assert syn["audit"]["all_verified"] is True

    code, aud = _dispatch(
        handler_cls,
        "POST",
        "/api/audit",
        {"answer": f"Valid {bundle.chunks[0].citation} and fake [fake.py:999-1010]"},
    )
    assert code == 200 and aud["hallucinated"] == 1 and aud["verified"] == 1



def test_collection_listing_react_codes_ignores_package_json(tmp_path: Path):
    repo = tmp_path / "react_app"
    (repo / "src" / "components").mkdir(parents=True)
    (repo / "package.json").write_text(
        '{"name":"app","dependencies":{"react":"19.0.0","react-dom":"19.0.0","react-scripts":"5.0.0"}}',
        encoding="utf-8",
    )
    (repo / "src" / "App.js").write_text(
        'import React from "react";\nexport function App() { return (<main>Hi</main>); }\n',
        encoding="utf-8",
    )
    (repo / "src" / "components" / "Hero.jsx").write_text(
        'export function Hero() { return (<section>Hero</section>); }\n',
        encoding="utf-8",
    )

    mgr = RepoManager(cache_dir=tmp_path / "cache", embedder_kind="mock")
    mgr.index_repository(str(repo), use_cache=False)
    handler_cls = make_handler(mgr)

    code, syn = _dispatch(handler_cls, "POST", "/api/synthesize", {"query": "give me all the react codes", "mode": "hybrid_rrf"})
    assert code == 200
    assert "src/App.js" in syn["answer"]
    assert "src/components/Hero.jsx" in syn["answer"]
    assert syn["audit"]["all_verified"] is True
