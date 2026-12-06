"""Phase 1 tests: ingestion, Tree-sitter chunker, context headers."""

from pathlib import Path
import json
import pytest

from repovera.ingest import (
    ingest_repository,
    parse_github_url,
    walk_repo,
    RepoIngestionError,
)
from repovera.chunker import chunk_source, chunk_repository, compute_chunk_id
from repovera.headers import build_context_header, build_embedding_payload


SAMPLE_REPO = Path(__file__).parent / "sample_repo"


def test_parse_github_url_variants():
    g1 = parse_github_url("https://github.com/pallets/flask")
    assert g1 and g1.owner == "pallets" and g1.repo == "flask" and g1.branch is None

    g2 = parse_github_url("https://github.com/pallets/flask.git")
    assert g2 and g2.owner == "pallets" and g2.repo == "flask"

    g3 = parse_github_url("https://github.com/pallets/flask/tree/main/src/flask")
    assert g3 and g3.owner == "pallets" and g3.repo == "flask"
    assert g3.branch == "main" and g3.subpath == "src/flask"


def test_walk_ignores_and_guards(tmp_path: Path):
    (tmp_path / "app.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("function a(){}", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "app.cpython-314.pyc").write_bytes(b"\x00\x01\x02")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "huge.py").write_text("x = 1\n" * 60_000, encoding="utf-8")  # >300 KB

    files, warnings, stats = walk_repo(tmp_path)
    assert files == ["app.py"]
    assert stats["skipped_large"] == 1
    assert any("exceeding 300 KB" in w for w in warnings)


def test_walk_file_cap(tmp_path: Path):
    for i in range(12):
        (tmp_path / f"f_{i:02d}.py").write_text(f"x = {i}\n", encoding="utf-8")
    files, warnings, _ = walk_repo(tmp_path, max_files=5)
    assert len(files) == 5
    assert any("capped at 5 files" in w for w in warnings)


def test_ingest_missing_local_dir():
    with pytest.raises(RepoIngestionError):
        ingest_repository("/nonexistent/path/to/repo_xyz_123")


def test_sample_repo_ingest_and_chunking():
    res = ingest_repository(str(SAMPLE_REPO))
    assert set(res.files) == {"auth.py", "database.py", "order_service.py", "payment_gateway.py"}

    chunks = chunk_repository(res.scan_dir, res.files)
    names = {c.qualified_name: c for c in chunks}
    assert "TokenService" in names
    assert "TokenService.verify_token" in names
    assert "DatabasePool.acquire" in names
    assert "execute_query_with_retry" in names
    assert "StripeGateway.charge" in names
    assert "OrderService.validate_checkout" in names

    vt = names["TokenService.verify_token"]
    assert vt.type == "method"
    assert vt.parent == "TokenService"
    assert vt.file == "auth.py"
    assert vt.start_line < vt.end_line
    assert vt.citation == f"[auth.py:{vt.start_line}-{vt.end_line}]"
    assert vt.id == compute_chunk_id("auth.py", vt.start_line, vt.end_line, "TokenService", "verify_token")
    assert "File: auth.py | Class: TokenService | Method: verify_token(self, token: str)" in vt.header
    assert "Validates token signature" in vt.header

    payload = vt.embedding_text
    assert payload.startswith(vt.header)
    assert vt.docstring in payload
    assert "hmac.compare_digest" in payload


def test_nested_functions_and_decorators():
    code = '''
@staticmethod
def outer(x):
    """Outer doc."""
    def inner(y):
        return y + 1
    return inner(x)
'''
    chunks = chunk_source(code.lstrip("\n"), "nested.py")
    by_name = {c.name: c for c in chunks}
    assert "outer" in by_name
    assert "inner" in by_name
    assert by_name["outer"].decorators == ["@staticmethod"]
    assert by_name["inner"].parent == "outer"
    assert by_name["inner"].type == "method"


def test_multi_language_chunking():
    # JavaScript
    js_chunks = chunk_source(
        "class Greeter { greet(name) { return name; } }\nconst add = (a, b) => a + b;\n",
        "app.js",
    )
    js_names = {c.qualified_name for c in js_chunks}
    assert "Greeter" in js_names
    assert "Greeter.greet" in js_names
    assert "add" in js_names

    # TypeScript
    ts_chunks = chunk_source(
        "export class Store { get(id: string): number { return 1; } }\nexport function helper(x: number): number { return x; }\n",
        "store.ts",
    )
    ts_names = {c.qualified_name for c in ts_chunks}
    assert "Store" in ts_names
    assert "Store.get" in ts_names
    assert "helper" in ts_names

    # Go
    go_chunks = chunk_source(
        "package main\ntype Server struct { port int }\nfunc (s *Server) Start() {}\nfunc main() {}\n",
        "main.go",
    )
    go_names = {c.name for c in go_chunks}
    assert {"Server", "Start", "main"}.issubset(go_names)

    # Java
    java_chunks = chunk_source(
        "public class Calc { public Calc() {} public int add(int a, int b) { return a + b; } }\n",
        "Calc.java",
    )
    java_names = {c.qualified_name for c in java_chunks}
    assert {"Calc", "Calc.add"}.issubset(java_names)

    # C / C++
    cpp_chunks = chunk_source(
        "struct Point { int x; int y; };\nint sum(int a, int b) { return a + b; }\n",
        "math.cpp",
    )
    cpp_names = {c.name for c in cpp_chunks}
    assert {"Point", "sum"}.issubset(cpp_names)

    # Rust
    rs_chunks = chunk_source(
        "pub struct Config { pub port: u16 }\nimpl Config { pub fn new() -> Self { Self { port: 80 } } }\nfn boot() {}\n",
        "lib.rs",
    )
    rs_names = {c.name for c in rs_chunks}
    assert {"Config", "new", "boot"}.issubset(rs_names)


def test_jupyter_and_fallback_splitter():
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Heading"]},
            {"cell_type": "code", "source": ["def train():\n", "    return 42\n"]},
        ]
    }
    nb_chunks = chunk_source(json.dumps(nb), "exp.ipynb")
    assert any(c.name == "train" and c.type == "function" for c in nb_chunks)

    md = "# Title\n\nParagraph one.\n\nParagraph two.\n"
    md_chunks = chunk_source(md, "README.md")
    assert len(md_chunks) >= 1
    assert md_chunks[0].type == "block"
    assert md_chunks[0].start_line == 1


def test_context_header_format():
    h = build_context_header(
        file_path="auth.py",
        chunk_type="method",
        name="verify_token",
        parent="TokenService",
        parameters="(self, token)",
        decorators=["@lru_cache"],
        docstring="Validates token.",
    )
    assert h == (
        "File: auth.py | Class: TokenService | Method: verify_token(self, token) "
        "| Decorators: [@lru_cache] | Summary: Validates token."
    )
    payload = build_embedding_payload(h, "Validates token.", "def verify_token(self, token): pass")
    assert payload.splitlines()[0] == h
