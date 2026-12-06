"""Tests verifying RepoVera answers questions across arbitrary programming languages."""

from pathlib import Path

from repovera.server import RepoManager, _execute_search_route
from repovera.router import route_query
from repovera.synth import synthesize_answer


def test_polyglot_repository_any_language(tmp_path: Path):
    repo = tmp_path / "polyglot_repo"
    repo.mkdir()

    # Go with receiver method
    (repo / "server.go").write_text(
        'package main\nimport "fmt"\ntype Server struct { Port int }\n'
        'func (s *Server) Start() {\n\thelperInit()\n\tfmt.Println(s.Port)\n}\n'
        'func helperInit() {}\n',
        encoding="utf-8",
    )

    # Rust with trait impl
    (repo / "engine.rs").write_text(
        'use std::io;\npub trait Runnable { fn run(&self); }\n'
        'pub struct Worker {}\n'
        'impl Runnable for Worker {\n\tfn run(&self) { dispatch(); }\n}\n'
        'fn dispatch() {}\n',
        encoding="utf-8",
    )

    # TypeScript
    (repo / "api.ts").write_text(
        'import { User } from "./models";\n'
        'export class ApiClient {\n\tfetchUser(id: string) { return parsePayload(id); }\n}\n'
        'export function parsePayload(raw: string) { return raw.trim(); }\n',
        encoding="utf-8",
    )

    # C# (fallback structured parser)
    (repo / "BillingService.cs").write_text(
        'using System;\nnamespace Billing {\n'
        '  // Computes invoice totals.\n'
        '  public class InvoiceCalculator {\n'
        '    public decimal ComputeTotal(decimal amount) {\n'
        '      return ApplyTax(amount);\n'
        '    }\n'
        '    private decimal ApplyTax(decimal amount) { return amount * 1.18m; }\n'
        '  }\n}\n',
        encoding="utf-8",
    )

    # Ruby (fallback structured parser)
    (repo / "notifier.rb").write_text(
        '# Sends user alerts.\nclass AlertMailer\n  def send_alert(user)\n    format_message(user)\n  end\nend\n',
        encoding="utf-8",
    )

    # SQL (fallback structured parser)
    (repo / "schema.sql").write_text(
        '-- Stores active sessions.\nCREATE TABLE user_sessions (\n  id INT PRIMARY KEY,\n  expires_at TIMESTAMP\n);\n',
        encoding="utf-8",
    )

    # Shell + Vue SFC + YAML
    (repo / "deploy.sh").write_text("#!/bin/bash\nfunction deploy_app() {\n  echo 'deploying'\n}\n", encoding="utf-8")
    (repo / "Widget.vue").write_text(
        "<template><div>{{ title }}</div></template>\n"
        "<script setup lang=\"ts\">\nexport function formatTitle(t: string) { return t.toUpperCase(); }\n</script>\n",
        encoding="utf-8",
    )
    (repo / "config.yaml").write_text("service:\n  port: 8080\n  mode: production\n", encoding="utf-8")

    mgr = RepoManager(cache_dir=tmp_path / "cache", embedder_kind="mock")
    bundle = mgr.index_repository(str(repo), use_cache=False)

    assert len(bundle.files) == 9
    qnames = {c.qualified_name for c in bundle.chunks}
    assert "Server.Start" in qnames
    assert "Worker.run" in qnames or "Runnable for Worker.run" in qnames
    assert "ApiClient.fetchUser" in qnames
    assert "InvoiceCalculator.ComputeTotal" in qnames
    assert "AlertMailer.send_alert" in qnames
    assert "user_sessions" in qnames
    assert "deploy_app" in qnames
    assert "formatTitle" in qnames

    # Verify cross-symbol CALLS edges in Go / Rust / TS / C#
    assert bundle.code_graph.stats()["edge_types"].get("CALLS", 0) >= 4
    cs_callers = bundle.code_graph.get_callers("ApplyTax")
    assert cs_callers["found"] and any(c["name"] == "ComputeTotal" for c in cs_callers["callers"])

    # Ask questions targeting each language, specific files, and repo overview
    questions = [
        "What does BillingService.cs do?",
        "Explain schema.sql",
        "How does Server.Start work in server.go?",
        "Investigate AlertMailer.send_alert in notifier.rb",
        "What files and languages are in this repository?",
        "How does Widget.vue formatTitle work?",
    ]
    for q in questions:
        dec = route_query(q, bundle.known_symbols())
        res = _execute_search_route(bundle, q, dec.route, k=6)
        assert res["results"], f"No results for {q}"
        syn = synthesize_answer(q, res["chunks"], extra_context=res["extra_context"], use_llm=False)
        assert syn.answer
        assert syn.audit.all_verified is True, f"Citation check failed for {q}: {syn.audit}"
        assert syn.audit.total >= 1

    # Verify file-targeted query actually returns chunks from that file
    res_sql = _execute_search_route(bundle, "Explain schema.sql", "bm25_lexical", k=5)
    assert any(it["chunk"]["file"] == "schema.sql" for it in res_sql["results"])

    res_ov = _execute_search_route(bundle, "What files and languages are in this repository?", "hybrid_rrf", k=5)
    assert "9 files" in res_ov["extra_context"]
