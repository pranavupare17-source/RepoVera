# RepoVera — Complete Architecture & Pipeline Guide (Cloning to Retrieval, Synthesis & Auditing)

RepoVera is a **framework-free** (no LangChain, LlamaIndex, or LangGraph) repository-level Code Q&A, dependency impact analysis, and citation auditing application. It runs **100% offline by default** using local ONNX embeddings (`fastembed`), pure-Python Okapi BM25, a `NetworkX` AST knowledge graph, a deterministic ReAct loop, and an extractive grounded synthesizer—and seamlessly upgrades to Gemini LLM reasoning when `GEMINI_API_KEY` is configured.

---

## Table of Contents
1. [High-Level End-to-End Pipeline](#1-high-level-end-to-end-pipeline)
2. [Stage 1: Repository Ingestion & Cloning (`repovera/ingest.py`)](#2-stage-1-repository-ingestion--cloning-repoveraingestpy)
3. [Stage 2: Syntax-Aware AST Chunking (`repovera/chunker.py`)](#3-stage-2-syntax-aware-ast-chunking-repoverachunkerpy)
4. [Stage 3: Synthetic Context Headers (`repovera/headers.py`)](#4-stage-3-synthetic-context-headers-repoveraheaderspy)
5. [Stage 4: Embeddings & Dense Vector Index (`repovera/embedder.py`, `repovera/dense.py`)](#5-stage-4-embeddings--dense-vector-index-repoveraembedderpy-repoveradensepy)
6. [Stage 5: Code-Aware Okapi BM25 Index (`repovera/bm25.py`)](#6-stage-5-code-aware-okapi-bm25-index-repoverabm25py)
7. [Stage 6: Dependency Knowledge Graph (`repovera/graph.py`)](#7-stage-6-dependency-knowledge-graph-repoveragraphpy)
8. [Stage 7: Disk Caching, State Management & Startup (`repovera/server.py`)](#8-stage-7-disk-caching-state-management--startup-repoveraserverpy)
9. [Stage 8: Query Routing (`repovera/router.py`)](#9-stage-8-query-routing-repoverarouterpy)
10. [Stage 9: The 5 Retrieval Routes & Execution (`repovera/fusion.py`, `repovera/tools.py`, `repovera/agent.py`, `repovera/server.py`)](#10-stage-9-the-5-retrieval-routes--execution)
11. [Stage 10: Grounded Synthesis & Citation Auditing (`repovera/synth.py`, `repovera/auditor.py`)](#11-stage-10-grounded-synthesis--citation-auditing-repoverasynthpy-repoveraauditorpy)
12. [Stage 11: Change Recommendations, Insights, Route Compare & Self-Test (`repovera/recommend.py`, `repovera/server.py`)](#12-stage-11-change-recommendations-insights-route-compare--self-test)
13. [REST API Reference & Configuration](#13-rest-api-reference--configuration)

---

## 1. High-Level End-to-End Pipeline

RepoVera operates in two distinct phases: **Offline/Background Indexing** (triggered via `POST /api/clone-repo` or startup preload) and **Real-Time Query Execution** (triggered via `POST /api/search`, `POST /api/synthesize`, or `POST /api/compare`).

```mermaid
flowchart TD
    subgraph Indexing["Phase A: Ingestion & Multi-Index Construction"]
        In["GitHub URL / owner/repo / Local Path"] -->|"repovera/ingest.py"| Clone["Shallow git clone (--depth 1) or GitHub ZIP Fallback"]
        Clone --> Walk["walk_repo(): Ignore dirs, binary check, 300KB & 3000-file guards"]
        Walk --> Chunk["repovera/chunker.py: Tree-sitter CST + Polyglot Fallbacks"]
        Chunk --> Header["repovera/headers.py: Prepend 1-line Synthetic Context Header"]
        Header --> Dense["repovera/dense.py: L2-norm Embeddings + FAISS IndexFlatIP"]
        Header --> BM25["repovera/bm25.py: Code-aware Okapi BM25 Inverted Index"]
        Chunk --> Graph["repovera/graph.py: Two-Pass NetworkX DiGraph (CALLS/IMPORTS/INHERITS/CONTAINS)"]
        Dense --> Cache["data/cache/<cache_key>/ (meta, chunks, faiss, graph, url_map)"]
        Graph --> Cache
    end

    subgraph Querying["Phase B: Routing, Retrieval, Synthesis & Auditing"]
        Q["User Question + Mode (default: auto)"] --> Router["repovera/router.py: 5-Rule Deterministic Router"]
        Router -->|react_agent| ReAct["repovera/agent.py: 6-Tool While Loop (max 6 steps)"]
        Router -->|graph_traversal| GT["Blast Radius / Callers / Callees / Shortest Path"]
        Router -->|bm25_lexical| BM25Q["BM25 Lexical Search"]
        Router -->|dense_faiss| DenseQ["FAISS Cosine + 0.35 AST Symbol Boost"]
        Router -->|hybrid_rrf| RRF["repovera/fusion.py: Hybrid RRF (k=60, w=1.0/1.0/0.5)"]

        DenseQ --> RRF
        BM25Q --> RRF
        Graph --> RRF

        RRF --> Synth["repovera/synth.py: Gemini LLM or Extractive Synthesizer"]
        ReAct --> Synth
        GT --> Synth
        Synth --> Audit["repovera/auditor.py: Regex + Interval-Overlap Verifier"]
        Audit -->|"Hallucinated > 0 (Gemini)"| Repair["1-Shot Citation Repair Retry"]
        Repair --> Audit
    end
```

---

## 2. Stage 1: Repository Ingestion & Cloning (`repovera/ingest.py`)

When you submit a repository via the UI or `POST /api/clone-repo`, `ingest_repository()` handles target resolution, cloning/downloading, and file filtering.

### 2.1 Target Parsing (`parse_github_url`)
Accepts three input formats:
- **Local directory path** (e.g., `P:\Projects\MyApp` or `tests/sample_repo`): verified with `Path.exists()` and `is_dir()`. Reads current branch and short commit hash via `git rev-parse`.
- **`owner/repo` shorthand** (e.g., `pallets/flask`): converted to `https://github.com/owner/repo.git` only if it does not match an existing local directory.
- **Full GitHub URL**: supports `.git`, `/tree/<branch>`, and `/tree/<branch>/<subpath>` (e.g., `https://github.com/org/repo/tree/main/packages/core`). Also supports generic `http://`, `https://`, `git@`, and `ssh://` Git URLs.

### 2.2 Cloning & ZIP Archive Fallback
1. **Primary Method (`_try_git_clone`)**:
   - Runs `git clone --depth 1 --single-branch [--branch <branch>] <clone_url> <dest_dir>`.
   - Sets `GIT_TERMINAL_PROMPT=0` so private/missing repos never hang waiting for interactive credentials.
   - Enforces `CLONE_TIMEOUT_SEC = 120` seconds.
   - Cloned repos are persisted under `data/cache/repos/<owner>__<repo>__<branch>` (or a temporary folder if `repos_dir` is not given).
2. **GitHub ZIP Archive Fallback (`_download_github_zip`)**:
   - If `git clone` fails (e.g., `git` is missing or blocked) and the target is a GitHub repo, RepoVera downloads an archive ZIP directly from GitHub:
     - With branch specified: tries `/archive/refs/heads/<branch>.zip`, `/archive/refs/tags/<branch>.zip`, then `api.github.com/repos/.../zipball/<branch>`.
     - Without branch: tries `/archive/HEAD.zip`, `/archive/refs/heads/main.zip`, `/archive/refs/heads/master.zip`, then `api.github.com/repos/.../zipball`.
   - Reads optional `GITHUB_TOKEN` from `.env` as a `Bearer` header to raise GitHub rate limits.
   - Strips the archive's root directory prefix and rejects zip entries containing `..` (path-traversal protection).
   - Surfaces clear errors on HTTP `404` (not found), `403` (rate limit / private repo), or `401` (bad token).
3. **Subpath Isolation**:
   - If a `/tree/<branch>/<subpath>` URL was given, `scan_dir` is resolved inside `dest_dir` and verified via `candidate.relative_to(dest_dir.resolve())` so traversal outside the repo root is impossible.

### 2.3 Filesystem Walking & Demo Guards (`walk_repo`)
`os.walk(scan_dir)` traverses directories in **sorted deterministic order** with four filters:
- **Directory Pruning (`IGNORE_DIRS`)**: skips `.git`, `.svn`, `.hg`, `.bzr`, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.tox`, `.nox`, `venv`, `.venv`, `env`, `.env`, `node_modules`, `dist`, `build`, `target`, `.next`, `.nuxt`, `out`, `coverage`, `.eggs`, `.idea`, `.vscode`, any `*.egg-info`, and hidden dot-directories (except `.github` so CI workflows remain indexable).
- **Size Guard (`MAX_FILE_BYTES`)**: skips any file larger than `300 * 1024` bytes (`300 KB`) and records a warning.
- **File Count Cap (`MAX_FILES`)**: stops collecting after `3000` indexable files and records a warning.
- **Binary Filter (`_is_binary_file`)**: skips known binary extensions (`BINARY_EXTENSIONS`: images, PDFs, Office docs, compiled binaries, archives, fonts, media, SQLite/FAISS/pickle/ONNX files, `.lock`, `.po`/`.mo`), `.min.js` / `.min.css`, and any file containing a null byte (`b"\x00"`) in its first 1024 bytes.

---

## 3. Stage 2: Syntax-Aware AST Chunking (`repovera/chunker.py`)

Instead of naive fixed-token sliding windows that cut functions in half, RepoVera parses source files into syntax-bounded `CodeChunk` units.

### 3.1 Tree-sitter Primary Languages (`EXT_TO_LANG`)
Uses `tree-sitter==0.25.2` (trying `tree_sitter_language_pack` first, then individual `tree_sitter_*` wheels) for **9 languages**:
- **Python** (`.py`, `.pyw`): `class_definition`, `function_definition`, plus `decorated_definition` wrapper handling.
- **JavaScript / JSX** (`.js`, `.jsx`, `.mjs`, `.cjs`): `class_declaration`, `function_declaration`, `method_definition`, `arrow_function`.
- **TypeScript / TSX** (`.ts`, `.tsx`): `class_declaration`, `function_declaration`, `method_definition`, `arrow_function`.
- **Go** (`.go`): `type_spec`, `function_declaration`, `method_declaration` (extracts receiver type as `parent`).
- **Java** (`.java`): `class_declaration`, `interface_declaration`, `method_declaration`, `constructor_declaration`.
- **C / C++** (`.c`, `.h`, `.cpp`, `.cc`, `.cxx`, `.hpp`, `.hh`, `.hxx`): `class_specifier`, `struct_specifier`, `function_definition` (walks nested declarators).
- **Rust** (`.rs`): `struct_item`, `trait_item`, `impl_item` (handles `Trait for Type`), `function_item`.

### 3.2 Recursive CST Traversal (`_traverse_cst` — Algorithm 1)
For each parsed CST:
- **Classes**: emits a `class` chunk covering `[start_line, end_line]`, then descends into its `body` with `parent_scope` updated to `Class` (or `Outer.Class`) so inner methods become `method` chunks.
- **Functions & Methods**: emits a `method` chunk if `parent_scope` (or Go receiver) is present, otherwise a `function` chunk; descends into nested functions/closures with `nested_scope`.
- **Arrow Functions**: keeps named bindings (`const foo = () => ...`, object pairs, assignments) and multi-line callbacks (`>= 3` lines), skipping tiny single-line inline callbacks like `.map(x => x + 1)`.
- **Metadata Extraction**:
  - **Parameters**: normalized single-line signature text.
  - **Decorators / Annotations**: Python `@decorator`s and Java/TS annotations.
  - **Docstrings / Leading Comments**: Python leading string literal in function/class body, or up to 10 contiguous preceding `//`, `#`, or `/* ... */` comment lines.

### 3.3 Polyglot & Fallback Chunkers
For files outside the 9 Tree-sitter grammars:
1. **Jupyter Notebooks (`.ipynb`, `_chunk_jupyter`)**: parses JSON cells, extracts `"code"` cells, chunks each with Python Tree-sitter using cumulative `line_offset` (or emits a `cell_<n>` block).
2. **Single-File Components (`.vue`, `.svelte`, `_chunk_sfc`)**: extracts the `<script>` tag body, parses it with JS or TS Tree-sitter (preserving line offsets), and adds paragraph blocks for template/style sections.
3. **Structured Regex Chunker (`_chunk_structured_fallback`)**: for Ruby, PHP, C#, Kotlin, Swift, Scala, Dart, Lua, Shell, PowerShell, SQL (`CREATE TABLE/VIEW/FUNCTION/PROCEDURE/TRIGGER`), and R—extracts preamble blocks, class/struct/module boundaries, function/method blocks, and leading comments.
4. **Paragraph-and-Block Splitter (`split_paragraph_blocks`)**: for Markdown, YAML, JSON, TOML, HTML, CSS, Dockerfile, Makefile, plain text, or Tree-sitter files with no classes/functions. Cuts at blank lines, merges tiny adjacent blocks up to `max_block_lines = 40` (`60` in SFC fallback), splits oversized blocks at 40 lines, and uses Markdown `#` headings as chunk names.

### 3.4 Deterministic Chunk IDs (Eq. 1)
Every `CodeChunk` receives a deterministic ID:
$$\text{id} = \text{SHA256}(\text{file} \parallel \text{start\_line} \parallel \text{end\_line} \parallel \text{parent} \parallel \text{name})[:16]$$
This guarantees repeatable caching, citation matching, and graph linkage across runs. Each chunk also exposes `.citation` (`[file:start_line-end_line]`) and `.qualified_name` (`parent.name` or `name`).

---

## 4. Stage 3: Synthetic Context Headers (`repovera/headers.py`)

Before indexing a chunk into FAISS or BM25, RepoVera prepends a single-line synthetic context header (`build_context_header`) so embeddings and lexical search always retain file, class, signature, decorator, and docstring context—even for short methods.

- **Format**:
  ```text
  File: <file_path> | Class: <parent> | Method: <name><params> | Decorators: [<decs>] | Summary: <docstring_summary>
  ```
  *(Top-level functions use `Function: <name><params>`, classes use `Class: <name>`, and fallback blocks use `Block: <name>`. Docstring summaries are collapsed to one line capped at `240` characters.)*
- **Embedding Payload (`build_embedding_payload`)**:
  ```text
  <header>
  <docstring (if present)>
  <raw source>
  ```

---

## 5. Stage 4: Embeddings & Dense Vector Index (`repovera/embedder.py`, `repovera/dense.py`)

### 5.1 Pluggable Embedding Providers (`get_embedder`)
Configured via `EMBEDDER` in `.env`:

| Mode | Class | Model / Mechanism | Dimension | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `local` *(default)* | `LocalFastEmbedder` | `fastembed` (`BAAI/bge-small-en-v1.5` ONNX) | `384` | Truncates input to `max_chars=480`, batch size `64`. Uses `data/cache/fastembed` (`local_files_only=True` if cached). Falls back to `MockEmbedder` if model load fails offline. |
| `gemini` | `GeminiEmbedder` | `google-genai` (`text-embedding-004`) | `768` | Requires `GEMINI_API_KEY`. |
| `openai` | `OpenAIEmbedder` | OpenAI REST API (`text-embedding-3-small`) | `1536` | Requires `OPENAI_API_KEY`. |
| `mock` | `MockEmbedder` | MD5-seeded Gaussian sum per token | `384` | 100% deterministic offline embedder used for fast unit tests. |

All providers apply **L2 normalization** (`l2_normalize`, Eq. 2):
$$\hat{v} = \frac{v}{\max(\|v\|_2, 10^{-12})}$$

### 5.2 FAISS IndexFlatIP & AST Symbol Boost (`DenseIndex`)
- Vectors are stored in `faiss.IndexFlatIP(dim)`. Because vectors are L2-normalized, inner product equals **exact cosine similarity**.
- During `DenseIndex.search(query, embedder, k=8)`:
  1. Embeds and L2-normalizes the query.
  2. Retrieves a candidate pool of size `min(max(4 * k, 30), N)` from FAISS.
  3. Extracts lowercased alphanumeric query tokens $T_q = \text{extract\_query\_tokens}(q)$.
  4. Applies **AST Symbol Boost** (`SYMBOL_BOOST_LAMBDA = 0.35`, Eq. 3):
     $$\text{score}(q, c) = \cos(\hat{q}, \hat{c}) + \lambda \cdot \mathbb{I}[\text{name}(c) \in T_q \lor \text{parent}(c) \in T_q]$$
     where $\lambda = 0.35$ and parent matching also checks dotted parent segments.
  5. Re-sorts the pool by boosted score and returns the top $k$ `DenseHit` objects.

---

## 6. Stage 5: Code-Aware Okapi BM25 Index (`repovera/bm25.py`)

Implemented from scratch in pure Python (`BM25Index`) over each chunk's `embedding_text`.

### 6.1 Code-Aware Tokenizer (`code_tokenize`)
Matches `[a-zA-Z0-9_]+`, keeps the full lowercased identifier, **and** splits both `snake_case` and `camelCase` into sub-tokens:
- `verify_token` → `['verify_token', 'verify', 'token']`
- `DatabasePool` → `['databasepool', 'database', 'pool']`
- Handles acronyms like `HTTPServer` → `['httpserver', 'http', 'server']` and mixed `get_userID` → `['get_userid', 'get', 'userid', 'user', 'id']`.

### 6.2 Okapi BM25 Scoring (Eq. 4–5)
Constants: $k_1 = 1.5$, $b = 0.75$.
- **Inverse Document Frequency (Eq. 4)**:
  $$\text{IDF}(t) = \ln\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1\right)$$
- **Document Score (Eq. 5)** summed over unique query terms `set(code_tokenize(query))`:
  $$\text{Score}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{\text{tf}(t, d) \cdot (k_1 + 1)}{\text{tf}(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

---

## 7. Stage 6: Dependency Knowledge Graph (`repovera/graph.py`)

`CodeGraph` builds a directed property graph $G = (V, E)$ in `networkx.DiGraph` using a two-pass AST visitor.

### 7.1 Graph Schema
- **Node Kinds**:
  - `file` (`file::<rel_path>`)
  - `class`, `function`, `method` (`sym::<rel_path>::<qualified_name>`)
  - `module` (`mod::<module_name>` for external/unresolved imports)
  - `external` (`ext::<symbol_name>` for stdlib/external calls)
- **Edge Types**:
  - `CONTAINS`: `file -> class/function` or `class -> method`
  - `IMPORTS`: `file -> internal_file` or `file -> mod::external`
  - `INHERITS`: `class/type -> base_class/trait`
  - `CALLS` (with `line` attribute): `caller_scope -> callee`

### 7.2 Two-Pass Construction
1. **Pass 1 (`_pass1_register_nodes`)**:
   - Registers every walked file as a `file` node and builds `module_to_file` mappings (dotted module paths, `__init__.py` package roots, `src.` prefix stripping, and file stems).
   - Registers all non-`block` `CodeChunk`s (`class`, `function`, `method`), populates `file_symbols`, `class_methods`, `repo_symbols`, `repo_qualified`, and adds `CONTAINS` edges.
2. **Pass 2 (`_pass2_extract_relations`)**:
   - **Python Visitor (`_visit_python_file`)**:
     - Collects `import` and `from ... import ...` aliases (`imported_symbols`, `imported_modules`).
     - Collects parameter type annotations (`typed_parameter`, `typed_default_parameter`) and assignments (`x = Class()`), propagating `self.x` types from `__init__` to class scope.
     - Resolves calls in 5 priority steps:
       1. `self.method()` → sibling method on class or inherited base classes; or tracked `var.method()` type hint.
       2. Unqualified `foo()` in the same file (`file_symbols`).
       3. Imported symbol or `module.func()` / `Class.method()`.
       4. Repo-wide symbol match (ignoring `STDLIB_BUILTINS` like `print`, `len`, `get`, `append`, `console.log`, etc., so builtins don't collide with repo methods).
       5. Unresolved calls → `ext::<name>` node.
   - **Generic Tree-sitter Visitor (`_visit_generic_file` for JS/TS/TSX/Go/Java/C/C++/Rust)**:
     - Extracts ES/CommonJS `import`/`require`, Go imports, Java imports, Rust `use`, C/C++ `#include`.
     - Extracts inheritance (`extends`, `implements`, C++ base clauses, Rust `impl Trait for Type`).
     - Resolves `call_expression` / `method_invocation` and **JSX component renders** (`<ComponentName />` in JS/TS/TSX) as `CALLS` edges.
   - **Fallback Visitor (`_visit_fallback_chunks`)**:
     - Regex scan for imports, inheritance, and function calls on non-Tree-sitter languages.

### 7.3 Graph Algorithms & Metrics
- **Symbol Resolution (`resolve_symbol`)**: resolves full node IDs, exact `qualified_name`, short `name` (picking highest `in_degree` on ambiguity), case-insensitive matches, and substring matches.
- **Structural In-Degree (`symbol_indegree`, Eq. 7)**:
  $$\text{InDeg}(v) = |\{u : (u, v) \in E_{\text{CALLS}} \cup E_{\text{INHERITS}}\}|$$
- **Reverse-BFS Blast Radius (`blast_radius` — Algorithm 2)**:
  - Performs breadth-first traversal **backwards** along incoming `CALLS`, `INHERITS`, and `CONTAINS` edges up to `BLAST_RADIUS_DEPTH = 5`, grouping impacted upstream callers/dependents into Tier 1 through Tier 5 (excluding `file` nodes from tier entries while tracking visited nodes).
- **Shortest Call Path (`shortest_call_path`)**:
  - Runs unweighted `nx.shortest_path` on the `CALLS` $\cup$ `INHERITS` subgraph first; if no path exists there, falls back to the full graph (including `CONTAINS`/`IMPORTS`).

---

## 8. Stage 7: Disk Caching, State Management & Startup (`repovera/server.py`)

`RepoManager` coordinates thread-safe state (`threading.RLock()`), background indexing, and disk persistence under `data/cache/`.

### 8.1 Cache Artifacts
Each indexed repository is saved under `data/cache/<cache_key>/`:
- `meta.json`: `source`, `repo_name`, `branch`, `commit`, relative `scan_dir`, `files`, `warnings`, `embedder_name`, `chunk_count`, `file_count`, `graph_stats`.
- `chunks.json`: serialized `CodeChunk` array.
- `dense.faiss` + `dense_meta.json`: binary FAISS index + dimension/embedder metadata.
- `graph.json`: `nx.node_link_data(graph)`.
- `data/cache/url_map.json`: maps normalized URLs (`https://github.com/owner/repo[@branch][/subpath]`, `owner/repo`, local paths) to `<cache_key>`.

### 8.2 Cache Validation & Rebuild
When `use_cache=True`, `_try_load_from_cache()` only reuses a cached bundle if:
1. `meta["embedder_name"] == active_embedder.name` (prevents dimension/model mismatch if you switch `EMBEDDER` in `.env`).
2. Requested `branch` matches `meta["branch"]`.
3. `scan_dir` still exists on disk (needed by `/api/file` to serve full source files).
On cache hit, BM25 is rebuilt in memory from `chunks.json` in milliseconds while FAISS and Graph load directly from disk.

### 8.3 Background Indexing & Server Startup
- `POST /api/clone-repo` (when `sync` is false) runs `index_repository()` on a daemon thread and reports live stages (`cloning` → `parsing` → `embedding` → `graph` → `ready`) via `GET /api/index-progress` (polling JSON or Server-Sent Events `text/event-stream`).
- On startup, `ensure_default_loaded()` tries to preload cached `pallets/flask` or `bottlepy/bottle`, or falls back to `tests/sample_repo`.
- `main()` binds to `PORT` (default `8000`) and auto-falls back across `[8000, 8080, 8001, 8002, 8081]` if busy.

---

## 9. Stage 8: Query Routing (`repovera/router.py`)

When `mode="auto"` (default), `route_query(query, known_symbols, forced_mode)` applies **5 top-to-bottom deterministic rules** and returns a `RouteDecision(route, reason, forced)`:

| Priority | Route Selected | Trigger Condition | Example |
| :---: | :--- | :--- | :--- |
| Override | `<forced_mode>` | `forced_mode` is provided and `!= "auto"` | User explicitly picks `dense_faiss` |
| **1** | `react_agent` | Regex matches multi-step investigation wording: `investigate`, `trace`, `step-by-step`, `walk through`, `full flow`, `end-to-end`, `diagnose`, `deep dive` | `"Trace the end-to-end complaint submission flow..."` |
| **2** | `graph_traversal` | Regex matches structural dependency wording: `blast radius`, `callers`/`callees`, `who calls`/`what calls`/`called by`, `call path`/`shortest path`, `path from/between`, `impact`, `modified`, `what breaks`, `if ... changed`, `inherit`/`subclass`, `dependencies of`, `similar changes`, `recommend changes`, `co-changes` | `"What is the blast radius if roleMiddleware is modified?"` |
| **3** | `bm25_lexical` | Query token matches a known AST symbol (excluding stopwords) **or** has identifier syntax (`dotted.symbol`, `snake_case`, `camelCase`, `PascalCase`) | `"Where is generateTicketId defined?"` |
| **4** | `dense_faiss` | Starts with conceptual phrasing (`how does `, `why does `, `why is `, `what is the purpose`, `explain `, `describe `, `how do `, `what prevents `, `how are `) **or** contains `?`, **AND** $\le 1$ overlap with split AST symbol vocabulary and $0$ paired multi-part symbol hits | `"How does the system protect against unauthorized access?"` |
| **5** | `hybrid_rrf` | Default for technical queries combining natural-language intent with codebase terms | `"How does the system handle SLA breaches and escalations?"` |

---

## 10. Stage 9: The 5 Retrieval Routes & Execution

Implemented across `repovera/fusion.py`, `repovera/tools.py`, `repovera/agent.py`, and `_execute_search_route()` in `repovera/server.py`.

### 10.1 Route 1: `dense_faiss`
Runs `DenseIndex.search(query, embedder, k)` using L2-normalized FAISS cosine similarity + `+0.35` AST symbol boost.

### 10.2 Route 2: `bm25_lexical`
Runs `BM25Index.search(query, k)` using `code_tokenize` + Okapi BM25 ($k_1=1.5, b=0.75$).

### 10.3 Route 3: `hybrid_rrf` (`repovera/fusion.py`)
Combines three ranked signals over a candidate pool of size $\min(\max(4k, 30), N)$:
1. **Dense FAISS ranks** ($w_{\text{dense}} = 1.0$)
2. **BM25 Lexical ranks** ($w_{\text{bm25}} = 1.0$)
3. **Graph In-Degree ranks** ($w_{\text{graph}} = 0.5$) — ranks chunks by `symbol_indegree` (Eq. 7)

Scores are fused via **Reciprocal Rank Fusion (Eq. 6)** with $k_{\text{RRF}} = 60$:
$$\text{RRF}(c) = \sum_{m \in \{\text{dense}, \text{bm25}, \text{graph}\}} w_m \cdot \frac{1}{60 + \text{rank}_m(c)}$$
Tie-breaking favors chunks retrieved by dense or BM25 over pure graph-only hubs, and preserves `dense_rank`, `bm25_rank`, `graph_rank`, and `graph_indegree` for the UI **Evidence Rank Matrix**.

### 10.4 Route 4: `graph_traversal` (`_execute_search_route`)
1. Finds symbols mentioned in the query via `_find_mentioned_symbols(query, toolbox)` (falls back to top 3 `dense_faiss` non-block hits if no symbol is explicitly named).
2. Dispatches to the matching `RepoToolbox` graph operation:
   - `"path"` or `"between"` with $\ge 2$ symbols → `find_call_path(sym1, sym2)`
   - `"callee"` or `"what does ... call"` → `get_callees(sym)`
   - `"caller"` or `"who calls"` → `get_callers(sym)`
   - Default → `get_blast_radius(sym, max_depth=5)`
3. Collects all touched `CodeChunk`s (target + callers/callees/path nodes/impacted tiers) for downstream synthesis and citation auditing.

### 10.5 Route 5: `react_agent` (`repovera/tools.py`, `repovera/agent.py`)
Runs an explicit `while step_num < max_steps` (`DEFAULT_MAX_STEPS = 6`) ReAct loop over **6 read-only tools** in `RepoToolbox`:

| Tool | Layer | Action |
| :--- | :--- | :--- |
| `code_search(query, k=5)` | FAISS | Dense cosine search with AST symbol boost |
| `view_symbol(symbol)` | AST | Returns full source, parameters, docstring, and citation |
| `get_callers(symbol)` | Graph | Incoming `CALLS` edges + call-site line numbers |
| `get_callees(symbol)` | Graph | Outgoing `CALLS` edges invoked by `symbol` |
| `find_call_path(source, target)` | Graph | Shortest directed path between two symbols |
| `get_blast_radius(symbol, max_depth=5)` | Graph | Reverse-BFS upstream impact tiers up to depth 5 |

- **Gemini Engine (`_run_gemini_react`)**: Prompts `gemini-2.5-flash` (configurable via `GEMINI_CHAT_MODEL`) to output JSON `{thought, action, action_input, final_answer}` step by step, accumulating observations and chunks until `action == "FINISH"` or `max_steps` is reached. Automatically falls back to the deterministic engine if an LLM call fails.
- **Deterministic Engine (`_run_deterministic_react`)**: Runs without any LLM key! Detects mentioned symbols, filenames, and intent keywords (`caller`, `callee`, `blast radius`, `path`, `trace`, `investigate`), builds a deduplicated action queue, reactively queues follow-up `view_symbol` / `get_callers` / `get_blast_radius` calls from tool observations (e.g., after `code_search` discovers a top symbol or `get_callers` finds an upstream caller), and assembles a grounded answer (`_compose_fallback_answer`) directly from tool observations.

### 10.6 Query-Time Context Helpers (`repovera/server.py`)
For `hybrid_rrf`, `dense_faiss`, and `bm25_lexical`, `_execute_search_route()` also applies three practical boosters:
- **Explicit File Mention Boost (`_match_files_in_query`)**: if the query mentions a repo file path or filename, chunks from that file are surfaced at the top of `results`.
- **Repo Overview Context (`_build_repo_overview_context`)**: for queries like `"overview"`, `"what files"`, or `"what languages"`, injects exact file/chunk counts, top languages, and sample files.
- **Collection Listing Context (`_build_collection_listing_context`)**: for queries like `"give me all react..."` or `"list all ..."`, gathers matching source files (up to 12) so the synthesizer cites real files instead of missing scattered matches.

---

## 11. Stage 10: Grounded Synthesis & Citation Auditing (`repovera/synth.py`, `repovera/auditor.py`)

### 11.1 Grounded Synthesis (`synthesize_answer`)
- **Gemini Mode (`_gemini_synthesize`)**: Formats up to 8 retrieved chunks (`--- CHUNK [file:start-end] ---`, header, up to 2000 chars of source) plus any `extra_context` (graph summary, recommendations, or ReAct findings) and instructs the model to cite every factual claim inline using `[file:start-end]`.
- **Extractive Fallback (`_extractive_synthesize`)**: When offline (`GEMINI_API_KEY` unset) or if Gemini fails, builds a deterministic summary from the top 5 chunks—combining `qualified_name`, `parameters`, language/type, first docstring line, up to 3 meaningful non-comment source lines, and the chunk's exact `[file:start-end]` citation.

### 11.2 Interval-Overlap Citation Auditor (`audit_citations` — Eq. 8–9)
1. Extracts every `[file:start-end]` or `[file:line]` token using regex:
   ```regex
   \[([A-Za-z0-9_./\\-]+):(\d+)(?:-(\d+))?\]
   ```
2. Normalizes paths (`norm_path`: converts `\` to `/`, strips leading `./` and `/`).
3. Verifies each citation $(f_c, s_c, e_c)$ against all retrieved chunks $(f_r, s_r, e_r)$ using **Eq. 8**:
   $$\text{verified}(c) \iff \exists r \in \text{Retrieved} : \text{norm}(f_c) = \text{norm}(f_r) \;\land\; \neg(e_c < s_r \lor s_c > e_r)$$
4. Computes **Faithfulness % (Eq. 9)**:
   $$\text{Faithfulness} = \frac{\text{verified}}{\text{total}} \times 100\%$$
   *(Returns `100.0%` if `total == 0`.)*

### 11.3 One-Shot Repair & UI Stress Test
- **1-Shot Repair**: In Gemini mode, if `report.hallucinated > 0`, RepoVera sends a second repair prompt listing the invalid citations and the allowed `valid_cites`, then re-audits the repaired answer (`repaired = True`).
- **Test Fake Citation (UI Button)**: Appends `[Auditor Stress-Test] Injected unverified claim [__hallucinated_demo__.py:999-1015].` to the current answer and sends it to `POST /api/audit`, proving live in the UI that ungrounded citations drop the Faithfulness meter and render as unverified red chips.

---

## 12. Stage 11: Change Recommendations, Insights, Route Compare & Self-Test

### 12.1 Similar-Change Recommendations (`recommend_similar_changes` — `repovera/recommend.py`)
Triggered by the **"Recommend similar changes"** button (`POST /api/recommend-changes`) or automatically during `graph_traversal` / change-related queries in `POST /api/synthesize`. It identifies sibling or coupled symbols that likely require parallel updates when a target symbol changes, scoring candidates across 3 signals:
- **Semantic & Lexical Similarity**: FAISS cosine similarity (`> 0.25`, weight `0.85`) and `code_tokenize` Jaccard overlap (`>= 0.14`, weight `0.7`).
- **Structural Siblings**: same parent class (`+0.45`), co-located same AST type in same file (`+0.18`), shared decorator (`+0.35`).
- **Call-Graph Peers**: calls a shared internal dependency (`+0.42`) or is co-called by the same caller (`+0.30`).

Risk badges are assigned as:
- **`high`**: combined score $\ge 0.85$ or graph `in_degree >= 3`
- **`medium`**: combined score $\ge 0.45$
- **`low`**: below `0.45`

### 12.2 Repository Insights (`compute_repo_insights`)
Returned by `GET /api/insights`:
- Top 12 languages/formats by chunk count.
- **Top 8 Architectural Hubs**: internal symbols sorted by highest `in_degree`.
- **Top 6 Entry Orchestrators**: symbols with `out_degree >= 2` and `in_degree <= 1`.

### 12.3 Side-by-Side Route Compare (`POST /api/compare`)
Executes **all 5 retrieval routes** (`hybrid_rrf`, `dense_faiss`, `bm25_lexical`, `graph_traversal`, `react_agent`) on the same query, records per-route millisecond latencies, shows what `auto` would choose, and computes **Consensus Citations** (citations appearing in $\ge 2$ routes).

### 12.4 9-Point Live System Self-Test (`GET /api/selftest`)
`run_selftest()` runs 9 automated live verification checks against the active repository:
1. Chunker produced $> 0$ chunks
2. FAISS dense top-$k$ returns hits
3. BM25 lexical top-$k$ returns hits
4. Graph contains `CALLS` edges
5. Blast radius succeeds on the most-called symbol
6. Shortest call path succeeds between a connected symbol pair
7. Router matches all 5 canonical Table IV query routes
8. Citation auditor flags an injected fake citation (`[__hallucinated_fake__.py:999-1020]`)
9. Deterministic ReAct agent completes within the 6-step budget

---

## 13. REST API Reference & Configuration

### 13.1 REST Endpoints (`repovera/server.py`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/`, `/index.html` | Serves the single-file dark-themed frontend UI |
| `GET` | `/api/status` | Active repo metadata, files, graph stats, cached repos, adaptive example questions |
| `GET` | `/api/index-progress` | Indexing progress JSON or SSE (`?stream=1` / `Accept: text/event-stream`) |
| `POST` | `/api/clone-repo` | Ingests & indexes GitHub URL, `owner/repo`, or local path (`sync` or background thread) |
| `POST` | `/api/search` | Direct retrieval across `auto`, `hybrid_rrf`, `dense_faiss`, `bm25_lexical`, `graph_traversal`, `react_agent` |
| `POST` | `/api/synthesize` | Retrieves evidence, generates grounded answer, runs citation audit + 1-shot repair |
| `POST` | `/api/compare` | Benchmarks all 5 routes side-by-side with latencies and multi-route consensus |
| `GET`/`POST` | `/api/recommend-changes` | Recommends related symbols with `high` / `medium` / `low` risk tags |
| `POST` | `/api/audit` | Audits arbitrary answer text against specified `chunk_ids` |
| `GET` | `/api/chunks` | Paginated chunk explorer (`?file=`, `?q=`, `?offset=`, `?limit=`) |
| `GET` | `/api/symbols` | Filterable AST symbol explorer sorted by `in_degree` (`?q=`, `?kind=`, `?limit=`) |
| `GET` | `/api/file` | Reads repository file with optional line highlights (`?path=`, `?start=`, `?end=`) |
| `GET` | `/api/graph` | Serialized `CodeGraph` nodes/edges payload (`?max_nodes=300`) |
| `GET` | `/api/blast-radius` | Reverse-BFS upstream impact tiers (`?symbol=`, `?depth=5`) + recommendations |
| `GET` | `/api/shortest-path` | Shortest directed call path (`?source=`, `?target=`) |
| `GET` | `/api/insights` | Language distribution, architectural hubs, and entry orchestrators |
| `GET` | `/api/selftest` | Runs the 9-point live verification suite on the active repo |

### 13.2 Environment Variables (`.env.example`)

```env
GEMINI_API_KEY=           # Optional: enables Gemini synthesis & Gemini ReAct controller
GEMINI_CHAT_MODEL=gemini-2.5-flash
EMBEDDER=local            # local (fastembed BAAI/bge-small-en-v1.5) | gemini | openai | mock
OPENAI_API_KEY=           # Optional: only used when EMBEDDER=openai
GITHUB_TOKEN=             # Optional: raises GitHub archive download rate limits
PORT=8000                 # Server port (falls back to 8080, 8001, 8002, 8081 if busy)
```

### 13.3 Running the Server & Tests

```powershell
# Start RepoVera web server
.\.venv\Scripts\python.exe -u -m repovera.server

# Run the automated test suite
.\.venv\Scripts\python.exe -m pytest tests/ -v -s
```
