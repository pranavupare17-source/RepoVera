"""Phase 5 tests: REST server, all endpoints, progress, compare, selftest, file inspector."""

import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
import pytest

from repovera.server import RepoManager, create_server, make_handler


SAMPLE_REPO = Path(__file__).parent / "sample_repo"


def _req(base_url: str, method: str, path: str, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_rest_api_end_to_end(tmp_path: Path):
    server, manager = create_server(
        host="127.0.0.1",
        port=0,
        cache_dir=tmp_path / "cache",
        embedder_kind="mock",
        preload_default=False,
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        # Before repo loaded
        try:
            code, st = _req(base, "GET", "/api/status")
        except urllib.error.URLError as exc:
            if "10013" in str(exc):
                pytest.skip("Localhost socket connect blocked by sandbox")
            raise
        assert code == 200 and st["ready"] is False

        # Clone/index local sample_repo via background thread
        code, res = _req(base, "POST", "/api/clone-repo", {"url": str(SAMPLE_REPO)})
        assert code == 202 and res["started"] is True

        # Poll /api/index-progress until ready
        prog = {}
        for _ in range(60):
            _, prog = _req(base, "GET", "/api/index-progress")
            if prog.get("done"):
                break
            time.sleep(0.05)
        assert prog.get("stage") == "ready" and prog.get("percent") == 100

        # Status & chunks & graph
        code, st = _req(base, "GET", "/api/status")
        assert code == 200 and st["ready"] is True and st["chunk_count"] >= 10
        assert len(st["example_questions"]) >= 3

        code, ch = _req(base, "GET", "/api/chunks?limit=50")
        assert code == 200 and ch["total"] >= 10

        code, gr = _req(base, "GET", "/api/graph")
        assert code == 200 and gr["stats"]["edge_types"]["CALLS"] >= 8

        code, br = _req(base, "GET", "/api/blast-radius?symbol=DatabasePool.acquire")
        assert code == 200 and br["found"] is True and br["impacted_count"] >= 4

        code, sp = _req(base, "GET", "/api/shortest-path?source=OrderService.validate_checkout&target=DatabasePool.acquire")
        assert code == 200 and sp["found"] is True and sp["hops"] >= 2

        code, fdata = _req(base, "GET", "/api/file?path=auth.py&start=10&end=20")
        assert code == 200 and "TokenService" in fdata["content"] and fdata["highlight_start"] == 10

        # Path traversal guard
        code, err = _req(base, "GET", "/api/file?path=../../etc/passwd")
        assert code in (403, 404) and "error" in err

        # Search across all modes
        for mode in ("auto", "hybrid_rrf", "dense_faiss", "bm25_lexical", "graph_traversal", "react_agent"):
            code, sres = _req(base, "POST", "/api/search", {"query": "Show blast radius if DatabasePool.acquire is modified", "mode": mode})
            assert code == 200 and sres["results"]

        # Synthesize + audit
        code, syn = _req(base, "POST", "/api/synthesize", {"query": "Investigate how verify_token is authenticated and trace all callers", "mode": "auto"})
        assert code == 200
        assert syn["route"] == "react_agent"
        assert syn["audit"]["total"] >= 1
        assert syn["audit"]["all_verified"] is True
        assert syn["agent_result"] and len(syn["agent_result"]["steps"]) >= 2

        # Compare all routes
        code, cmp_res = _req(base, "POST", "/api/compare", {"query": "How is token expiration verified in the database pool?"})
        assert code == 200
        assert len(cmp_res["routes"]) == 5
        assert all("latency_ms" in r and r["count"] >= 1 for r in cmp_res["routes"])

        # Self-test
        code, selftest = _req(base, "GET", "/api/selftest")
        assert code == 200
        assert selftest["passed"] is True
        assert selftest["passed_count"] == 9
    finally:
        server.shutdown()
        server.server_close()



def test_handler_in_process_all_routes(tmp_path: Path):
    """Exercise RepoVeraHandler HTTP logic in-process (works even in socket-restricted sandboxes)."""
    mgr = RepoManager(cache_dir=tmp_path / "cache", embedder_kind="mock")
    mgr.index_repository(str(SAMPLE_REPO))
    handler_cls = make_handler(mgr)

    def dispatch(method: str, path: str, body: dict | None = None):
        raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
        req_headers = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(raw_body)}\r\nContent-Type: application/json\r\n\r\n".encode("utf-8")
        rfile = io.BytesIO(req_headers + raw_body)
        wfile = io.BytesIO()

        class FakeSock:
            def makefile(self, mode, *a, **kw):
                return rfile if "r" in mode else wfile
            def sendall(self, data):
                wfile.write(data)
            def close(self):
                pass

        # Use BaseHTTPRequestHandler directly via mock socket
        h = handler_cls.__new__(handler_cls)
        h.rfile = io.BytesIO(raw_body)
        h.wfile = wfile
        h.requestline = f"{method} {path} HTTP/1.1"
        h.request_version = "HTTP/1.1"
        h.command = method
        h.path = path
        from email.message import Message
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

    code, st = dispatch("GET", "/api/status")
    assert code == 200 and st["ready"] is True
    code, cmp_res = dispatch("POST", "/api/compare", {"query": "DatabasePool.acquire"})
    assert code == 200 and len(cmp_res["routes"]) == 5
    code, selftest = dispatch("GET", "/api/selftest")
    assert code == 200 and selftest["passed"] is True
