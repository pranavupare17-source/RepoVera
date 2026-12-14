# RepoVera — Framework-Free Repository-Level Code Q&A

**Ask your codebase. Verify every answer.**

RepoVera is a framework-free (no LangChain, LlamaIndex, or LangGraph) repository-level Question Answering, Dependency Impact Analysis, and Citation Auditing web application. Paste **any public GitHub URL** (or local codebase path), index its AST structure, query across **5 specialized retrieval routes + Auto Router**, inspect caller/callee call graphs, and verify every `[file:start-end]` citation mathematically.

Runs **100% offline with zero API keys** via local embeddings (`fastembed` `BAAI/bge-small-en-v1.5`), pure-Python BM25, NetworkX call graphs, and a deterministic ReAct + extractive grounding engine — and upgrades seamlessly when `GEMINI_API_KEY` is provided.

> **Deep Dive:** Read [docs/REPOVERA_COMPLETE_GUIDE.md](docs/REPOVERA_COMPLETE_GUIDE.md) for a full walkthrough from cloning and AST chunking to retrieval, synthesis, and citation auditing, or check the reference paper at [docs/RepoVera_paper.pdf](docs/RepoVera_paper.pdf) and walkthrough video [RepoVera_Demo.mp4](RepoVera_Demo.mp4).

## Dashboard Features

* **Repository Indexing & Disk Cache Switcher**: Paste any public GitHub URL, `owner/repo` shorthand, `/tree/<branch>/<subpath>` URL, or local directory path. Live 5-stage progress stepper (`Cloning` → `Parsing` → `Embedding` → `Graph` → `Ready`) with instant disk-cache switching (`data/cache/`) and adaptive repository-specific example prompts.
* **Auto Router & 6 Query Modes**: Choose `Auto` (5-rule deterministic router) or force `Hybrid RRF`, `Dense`, `BM25`, `Graph`, or `ReAct` directly from the query bar, with live routing-reason badges and recent query history chips.
* **Answer Tab & Citation Auditing**: Grounded answers with inline clickable `[file:start-end]` citation chips, a real-time **Faithfulness** meter (`verified / total`), **`Test fake citation`** stress-test button (injects an ungrounded `[__hallucinated_demo__.py:999-1015]` reference to verify auditor detection), **`Recommend similar changes`** (semantic + sibling + call-graph peer updates tagged `high` / `medium` / `low` risk), plus **Copy** and **Export `.md`** report download.
* **Evidence Rank Matrix**: Per-channel rank table displaying `RRF / Score`, `Dense Rank`, `BM25 Rank`, `Graph Rank`, and structural `In-Degree` for every retrieved chunk.
* **Agent Timeline**: Step-by-step `Thought` → `Action` → `Action Input` → `Observation` trace across the 6 read-only codebase tools (`code_search`, `view_symbol`, `get_callers`, `get_callees`, `find_call_path`, `get_blast_radius`), with one-click re-run via ReAct.
* **Interactive Call Graph & Blast Radius**: Force-directed HTML5 Canvas dependency explorer with node legend, Depth-5 reverse-BFS **Blast Radius** impact tiers, and **2-Click Shortest Path** tracing between any two symbols.
* **Route Compare & Multi-Route Consensus**: Executes all 5 retrieval routes side-by-side on the active query, reporting millisecond latencies and highlighting consensus citations surfaced by multiple routes.
* **File & AST Symbol Inspector**: Searchable file tree and `in_degree`-sorted AST symbol explorer (`class`, `method`, `function`, `section`); clicking any citation chip opens the exact file and highlights its `[start-end]` line range.
* **Repo Insights & 9-Point System Self-Test**: Top-bar panels for language distribution, architectural hubs (`top_hubs`), entry orchestrators, and a live 9-check diagnostic suite (`/api/selftest`).

## Screenshots

### Hero
![RepoVera Hero](assets/screenshots/01-hero.png)

### Repository Indexing & System Self-Test
*Live 5-stage indexing, disk cache switching, 9-point self-test, and language/hub insights.*
![Repo Indexing and System Check](assets/screenshots/03-insights-selftest.png)

### Grounded Answer & Risk Recommendations
*Auto-routed answer with line-audited `[file:start-end]` citations, Faithfulness meter, and risk-tagged change suggestions.*
![Answer and Similar Changes](assets/screenshots/02-demo-answer.png)

### Syntax-Aware Chunking & Five Retrieval Routes
*Tree-sitter AST boundaries vs. fixed splits, plus the five core retrieval engines.*
![Syntax Chunking](assets/screenshots/09-problem-chunking.png)

![Retrieval Routes](assets/screenshots/10-retrieval-routes.png)

### Evidence Rank Matrix (Hybrid RRF)
*Per-channel ranks (`Dense`, `BM25`, `Graph`) and `In-Degree` fused via Reciprocal Rank Fusion (`k=60`).*
![Evidence Rank Matrix](assets/screenshots/04-evidence-matrix.png)

### ReAct Agent & Six Tools
*Explicit 6-tool loop logging every Thought, Action, Input, and Observation.*
![Agent Tools](assets/screenshots/11-agent-tools.png)

![ReAct Timeline](assets/screenshots/05-react-timeline.png)

### Interactive Call Graph & Blast Radius
*Force-directed dependency canvas with Depth-5 reverse-BFS tiers and 2-click shortest call paths.*
![Call Graph and Blast Radius](assets/screenshots/06-graph-blast-radius.png)

### Side-by-Side Route Compare & Consensus
*All 5 routes executed together with millisecond latencies and multi-route agreement.*
![Compare and Consensus](assets/screenshots/07-compare-consensus.png)

### File & AST Symbol Inspector
*Click any citation chip to highlight exact lines across files or filtered AST symbols.*
![Code and Symbol Inspector](assets/screenshots/08-code-symbol-inspector.png)

---

## System Architecture

```mermaid
flowchart TD
    User["User Query or GitHub URL"] --> API["REST API ThreadingHTTPServer (repovera/server.py)"]
    API -->|"POST /api/clone-repo"| Ingest["Ingestion & Guards (repovera/ingest.py)"]
    Ingest --> AST["Tree-sitter AST Chunker + Polyglot Fallbacks (repovera/chunker.py)"]
    AST --> Header["Synthetic Context Headers (repovera/headers.py)"]

    Header --> Dense["FAISS IndexFlatIP + BGE-small-en-v1.5"]
    Header --> BM25["Pure-Python Code BM25 (snake_case & camelCase)"]
    AST --> Graph["NetworkX Dependency DiGraph"]

    API -->|"POST /api/synthesize or /api/search"| Router["Rule-Based Auto Router (repovera/router.py)"]
    Router --> Dense
    Router --> BM25
    Router --> Graph
    Router --> RRF["Hybrid RRF Fusion (k=60, w=1.0 / 1.0 / 0.5)"]
    Router --> ReAct["6-Tool ReAct Agent (repovera/agent.py)"]

    Dense --> RRF
    BM25 --> RRF
    Graph --> RRF

    RRF --> Synth["Grounded Synthesizer (Gemini or Extractive Fallback)"]
    ReAct --> Synth
    Synth --> Audit["Citation Interval-Overlap Auditor (repovera/auditor.py)"]
```

---

## Tech Stack & Engineering Choices

| Layer | Choice | Details |
| :--- | :--- | :--- |
| **Core Pipeline** | Framework-Free Python | Zero LangChain / LlamaIndex / LangGraph; transparent equations & control loops |
| **AST Parsing** | `tree-sitter==0.25.2` + language grammars | Python, JS, TS/TSX, Go, Java, C, C++, Rust + `.ipynb`, SQL, YAML/JSON, HTML/CSS, Markdown fallbacks |
| **Embeddings** | `fastembed` (`BAAI/bge-small-en-v1.5`, 384-d) | Local CPU ONNX inference by default (`EMBEDDER=local`); `.env`-switchable to `gemini`, `openai`, or `mock` |
| **Vector Index** | `faiss-cpu` (`IndexFlatIP`) | L2-normalised exact cosine similarity over pool `min(max(4k, 30), N)` + $\lambda=0.35$ AST symbol boost |
| **Lexical Search** | Pure-Python Okapi BM25 | `k1=1.5`, `b=0.75`, splits `snake_case` & `camelCase` while keeping full tokens |
| **Dependency Graph** | `NetworkX` (`DiGraph`) | Two-pass AST visitor, 5-step call resolution, Depth-5 reverse-BFS blast radius, shortest path |
| **LLM & Fallback** | `google-genai` (`gemini-2.5-flash`) | Used when `GEMINI_API_KEY` is present; seamless deterministic ReAct + extractive grounding offline |
| **Server & Frontend** | `http.server.ThreadingHTTPServer` + single `index.html` | Non-blocking background indexing, CORS + JSON errors, Vanilla JS/CSS, Lenis, Canvas call graph |

---

## Package Layout

```text
RepoVera/
├── repovera/
│   ├── ingest.py       # GitHub URL parsing, shallow clone (120s), ZIP fallback, 300KB/3000-file guards
│   ├── chunker.py      # Tree-sitter AST chunking, polyglot fallbacks, deterministic SHA-256 IDs
│   ├── headers.py      # Synthetic single-line context headers prepended to chunks
│   ├── embedder.py     # Local fastembed, Gemini, OpenAI, and deterministic mock embedders
│   ├── dense.py        # FAISS IndexFlatIP + L2 normalisation + AST symbol boost (0.35)
│   ├── bm25.py         # Pure-Python BM25 inverted index with code-aware tokenizer
│   ├── graph.py        # NetworkX call/inheritance/import DiGraph, blast radius & shortest path
│   ├── fusion.py       # Reciprocal Rank Fusion (k=60) preserving per-channel ranks
│   ├── router.py       # Rule-based Auto Router with route + reason transparency
│   ├── tools.py        # 6 plain-function inspection tools & registry
│   ├── agent.py        # Explicit while-loop ReAct engine (deterministic & Gemini)
│   ├── synth.py        # Grounded synthesizer + 1-shot citation repair retry
│   ├── auditor.py      # Regex citation extraction & line-interval overlap verifier
│   ├── recommend.py    # Co-located/dependency/semantic change recommendations with risk levels & insights
│   └── server.py       # ThreadingHTTPServer REST API, disk caching & static asset serving
├── tests/              # 30 unit, API, polyglot, and integration benchmark tests
├── docs/
│   ├── REPOVERA_COMPLETE_GUIDE.md  # Full architecture & pipeline guide (cloning to auditing)
│   └── RepoVera_paper.pdf          # Research paper reference
├── assets/             # Route illustrations & UI screenshots
├── ppt_images/         # Dashboard feature snapshots
├── index.html          # Single-file dark-themed frontend workspace
├── requirements.txt
├── pytest.ini
└── .env.example
```

---

## Quick Start

> **Note for Windows Smart App Control users:**
> - Invoke Python modules via `.\.venv\Scripts\python.exe -m ...` rather than bare `pip.exe` / `pytest.exe` shims.
> - RepoVera imports `fastembed.TextEmbedding` without loading Pillow's `_imaging.*.pyd` C extension, preventing Windows Security blocks when running local embeddings.

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. (Optional) Configure environment variables — works 100% offline with defaults
copy .env.example .env

# 3. Launch the server (auto-falls back to 8080/8001 if 8000 is busy)
.\.venv\Scripts\python.exe -u -m repovera.server
```

Open **`http://127.0.0.1:8000`** in your browser.

### `.env` Configuration Options

```env
GEMINI_API_KEY=           # Optional: enables Gemini LLM synthesis & ReAct controller
GEMINI_CHAT_MODEL=gemini-2.5-flash
EMBEDDER=local            # local (fastembed BAAI/bge-small-en-v1.5) | gemini | openai | mock
GITHUB_TOKEN=             # Optional: increases GitHub API/zip archive rate limits
PORT=8000
```

---

## REST API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/status` | Active repo metadata, chunk/graph stats, cached repos, example questions |
| `GET` | `/api/index-progress` | Live indexing progress (`cloning`, `parsing`, `embedding`, `graph`, `ready`) via JSON or SSE |
| `POST` | `/api/clone-repo` | Clones/loads GitHub URL or local path in a background thread with disk caching |
| `POST` | `/api/search` | Direct retrieval across `auto`, `hybrid_rrf`, `dense_faiss`, `bm25_lexical`, `graph_traversal`, `react_agent` |
| `POST` | `/api/synthesize` | Retrieves evidence, generates grounded answer, runs citation audit + 1-shot repair |
| `POST` | `/api/compare` | Benchmarks all 5 routes side-by-side with latencies (`ms`) and multi-route consensus |
| `GET/POST` | `/api/recommend-changes` | Recommends related code targets with `high` / `medium` / `low` risk badges |
| `POST` | `/api/audit` | Audits arbitrary `[file:start-end]` citations against retrieved chunks |
| `GET` | `/api/chunks`, `/api/symbols`, `/api/file` | Paginated AST chunks, filterable symbol explorer, and line-highlighted file inspector |
| `GET` | `/api/graph`, `/api/blast-radius`, `/api/shortest-path`, `/api/insights` | Dependency graph payload, Depth-5 impact tiers, shortest call path, and hub metrics |
| `GET` | `/api/selftest` | Runs 9 live health & accuracy checks against the active indexed repository |

---

## Testing & Verification

Run the automated test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v -s
```

Observed results (`30 passed in 32.83s` on Windows Python 3.14):

| Channel | Avg Query Latency | Target |
| :--- | :---: | :---: |
| **Dense FAISS (`IndexFlatIP`)** | `0.2957 ms` | `< 5 ms` |
| **BM25 Lexical (`k1=1.5, b=0.75`)** | `0.0149 ms` | `< 10 ms` |
| **Graph Blast Radius (Depth 5)** | `0.0375 ms` | `< 20 ms` |
