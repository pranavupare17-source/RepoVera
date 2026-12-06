"""Syntax-aware Tree-sitter chunker (Section III-C, Algorithm 1, Table II)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from tree_sitter import Language, Node, Parser

from repovera.headers import build_context_header, build_embedding_payload

EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".pyw": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".rs": "rust",
}

EXT_TO_FALLBACK_LANG: dict[str, str] = {
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".scala": "scala",
    ".dart": "dart",
    ".lua": "lua",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".ps1": "powershell",
    ".sql": "sql",
    ".r": "r",
    ".vue": "vue",
    ".svelte": "svelte",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".sass": "sass",
    ".less": "less",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".xml": "xml",
    ".md": "markdown",
    ".rst": "rst",
    ".txt": "text",
}

CLASS_NODE_TYPES: dict[str, set[str]] = {
    "python": {"class_definition"},
    "javascript": {"class_declaration"},
    "typescript": {"class_declaration"},
    "tsx": {"class_declaration"},
    "go": {"type_spec"},
    "java": {"class_declaration", "interface_declaration"},
    "c": {"class_specifier", "struct_specifier"},
    "cpp": {"class_specifier", "struct_specifier"},
    "rust": {"struct_item", "trait_item", "impl_item"},
}

FUNCTION_NODE_TYPES: dict[str, set[str]] = {
    "python": {"function_definition"},
    "javascript": {"function_declaration", "method_definition", "arrow_function"},
    "typescript": {"function_declaration", "method_definition", "arrow_function"},
    "tsx": {"function_declaration", "method_definition", "arrow_function"},
    "go": {"function_declaration", "method_declaration"},
    "java": {"method_declaration", "constructor_declaration"},
    "c": {"function_definition"},
    "cpp": {"function_definition"},
    "rust": {"function_item"},
}

_PARSER_CACHE: dict[str, Optional[Parser]] = {}


def get_ts_parser(lang: str) -> Optional[Parser]:
    """Return a Tree-sitter Parser for lang, trying language-pack then individual packages."""
    if lang in _PARSER_CACHE:
        return _PARSER_CACHE[lang]

    parser: Optional[Parser] = None
    try:
        import tree_sitter_language_pack as tlp  # type: ignore

        parser = tlp.get_parser(lang)
    except Exception:
        parser = None

    if parser is None:
        try:
            lang_obj: Optional[Language] = None
            if lang == "python":
                import tree_sitter_python as tsp
                lang_obj = Language(tsp.language())
            elif lang == "javascript":
                import tree_sitter_javascript as tsjs
                lang_obj = Language(tsjs.language())
            elif lang == "typescript":
                import tree_sitter_typescript as tsts
                lang_obj = Language(tsts.language_typescript())
            elif lang == "tsx":
                import tree_sitter_typescript as tsts
                lang_obj = Language(tsts.language_tsx())
            elif lang == "go":
                import tree_sitter_go as tsgo
                lang_obj = Language(tsgo.language())
            elif lang == "java":
                import tree_sitter_java as tsjava
                lang_obj = Language(tsjava.language())
            elif lang == "c":
                import tree_sitter_c as tsc
                lang_obj = Language(tsc.language())
            elif lang == "cpp":
                import tree_sitter_cpp as tscpp
                lang_obj = Language(tscpp.language())
            elif lang == "rust":
                import tree_sitter_rust as tsrs
                lang_obj = Language(tsrs.language())
            if lang_obj is not None:
                parser = Parser(lang_obj)
        except Exception:
            parser = None

    _PARSER_CACHE[lang] = parser
    return parser


def compute_chunk_id(
    file_path: str,
    start_line: int,
    end_line: int,
    parent: str,
    name: str,
) -> str:
    """Eq. 1: first 16 hex characters of SHA256(f || sline || eline || P || name)."""
    raw = f"{file_path}|{start_line}|{end_line}|{parent}|{name}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class CodeChunk:
    id: str
    file: str
    start_line: int
    end_line: int
    type: str  # "class", "function", "method", "block"
    name: str
    parent: str = ""
    parameters: str = ""
    docstring: str = ""
    source: str = ""
    decorators: list[str] = field(default_factory=list)
    header: str = ""
    language: str = "text"

    @property
    def citation(self) -> str:
        return f"[{self.file}:{self.start_line}-{self.end_line}]"

    @property
    def embedding_text(self) -> str:
        return build_embedding_payload(self.header, self.docstring, self.source)

    @property
    def qualified_name(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["citation"] = self.citation
        d["qualified_name"] = self.qualified_name
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CodeChunk":
        allowed = {
            "id", "file", "start_line", "end_line", "type", "name", "parent",
            "parameters", "docstring", "source", "decorators", "header", "language",
        }
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_name(node: Node, source_bytes: bytes, lang: str) -> str:
    """Extract identifier name for a class or function node."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(name_node, source_bytes).strip()

    if lang == "rust" and node.type == "impl_item":
        type_node = node.child_by_field_name("type")
        trait_node = node.child_by_field_name("trait")
        if trait_node is not None and type_node is not None:
            return f"{_node_text(trait_node, source_bytes)} for {_node_text(type_node, source_bytes)}"
        if type_node is not None:
            return _node_text(type_node, source_bytes)

    if lang in ("c", "cpp") and node.type == "function_definition":
        decl = node.child_by_field_name("declarator")
        while decl is not None:
            if decl.type in {"identifier", "field_identifier", "qualified_identifier"}:
                return _node_text(decl, source_bytes).strip()
            inner = decl.child_by_field_name("declarator")
            if inner is None:
                for ch in decl.children:
                    if ch.type in {"identifier", "field_identifier", "qualified_identifier"}:
                        return _node_text(ch, source_bytes).strip()
                break
            decl = inner

    if node.type == "arrow_function" and node.parent is not None:
        p = node.parent
        if p.type == "variable_declarator":
            n = p.child_by_field_name("name")
            if n is not None:
                return _node_text(n, source_bytes).strip()
        elif p.type == "pair":
            k = p.child_by_field_name("key")
            if k is not None:
                return _node_text(k, source_bytes).strip()
        elif p.type == "assignment_expression":
            left = p.child_by_field_name("left")
            if left is not None:
                return _node_text(left, source_bytes).strip()

    for ch in node.children:
        if ch.type in {"identifier", "type_identifier", "property_identifier"}:
            return _node_text(ch, source_bytes).strip()
    return "<anonymous>"


def _extract_parameters(node: Node, source_bytes: bytes, lang: str) -> str:
    """Extract parameter list text including parentheses."""
    params_node = node.child_by_field_name("parameters")
    if params_node is not None:
        return " ".join(_node_text(params_node, source_bytes).split())

    for ch in node.children:
        if ch.type in {"parameters", "formal_parameters", "parameter_list"}:
            return " ".join(_node_text(ch, source_bytes).split())

    if lang in ("c", "cpp"):
        decl = node.child_by_field_name("declarator")
        while decl is not None:
            for ch in decl.children:
                if ch.type == "parameter_list":
                    return " ".join(_node_text(ch, source_bytes).split())
            decl = decl.child_by_field_name("declarator")
    return ""


def _strip_python_string(raw: str) -> str:
    raw = raw.strip()
    for prefix in ("r", "u", "f", "b", "fr", "rf", "rb", "br"):
        if raw.lower().startswith(prefix) and len(raw) > len(prefix) and raw[len(prefix)] in ("'", '"'):
            raw = raw[len(prefix) :]
            break
    for q in ('"""', "'''", '"', "'"):
        if raw.startswith(q) and raw.endswith(q) and len(raw) >= 2 * len(q):
            return raw[len(q) : -len(q)].strip()
    return raw


def _extract_docstring(node: Node, source_bytes: bytes, lang: str, lines: list[str]) -> str:
    """Extract Python docstring or leading doc comment."""
    if lang == "python":
        body = node.child_by_field_name("body")
        if body is not None:
            for ch in body.children:
                if ch.type == "expression_statement":
                    for sub in ch.children:
                        if sub.type == "string":
                            return _strip_python_string(_node_text(sub, source_bytes))
                    break
                elif ch.type not in {"comment"}:
                    break

    # Check leading comments on preceding lines
    start_row = node.start_point[0]
    comments: list[str] = []
    idx = start_row - 1
    while idx >= 0 and len(comments) < 10:
        ln = lines[idx].strip()
        if ln.startswith("//") or ln.startswith("#") or ln.startswith("*") or ln.startswith("/*") or ln.endswith("*/"):
            cleaned = re.sub(r"^(///?|#|/\*\*?|\*|\*/)\s?", "", ln)
            cleaned = re.sub(r"\*/$", "", cleaned).strip()
            if cleaned:
                comments.append(cleaned)
            idx -= 1
        elif not ln:
            break
        else:
            break
    if comments:
        comments.reverse()
        return " ".join(comments)
    return ""


def _collect_decorators(node: Node, source_bytes: bytes, extra_decorators: list[str]) -> list[str]:
    decs = list(extra_decorators)
    for ch in node.children:
        if ch.type in {"decorator", "annotation", "marker_annotation"}:
            decs.append(_node_text(ch, source_bytes).strip())
        elif ch.type == "modifiers":
            for sub in ch.children:
                if sub.type in {"decorator", "annotation", "marker_annotation"}:
                    decs.append(_node_text(sub, source_bytes).strip())
    return decs


def _is_meaningful_arrow(node: Node) -> bool:
    """Skip tiny single-line anonymous inline callbacks like .map(x => x + 1)."""
    if node.parent is not None and node.parent.type in {"variable_declarator", "pair", "assignment_expression"}:
        return True
    return (node.end_point[0] - node.start_point[0]) >= 2


def _make_chunk(
    file_path: str,
    start_line: int,
    end_line: int,
    chunk_type: str,
    name: str,
    parent: str,
    parameters: str,
    docstring: str,
    source: str,
    decorators: list[str],
    language: str,
) -> CodeChunk:
    cid = compute_chunk_id(file_path, start_line, end_line, parent, name)
    header = build_context_header(
        file_path=file_path,
        chunk_type=chunk_type,
        name=name,
        parent=parent,
        parameters=parameters,
        decorators=decorators,
        docstring=docstring,
    )
    return CodeChunk(
        id=cid,
        file=file_path,
        start_line=start_line,
        end_line=end_line,
        type=chunk_type,
        name=name,
        parent=parent,
        parameters=parameters,
        docstring=docstring,
        source=source,
        decorators=decorators,
        header=header,
        language=language,
    )


def _traverse_cst(
    node: Node,
    source_bytes: bytes,
    lines: list[str],
    file_path: str,
    lang: str,
    parent_scope: str,
    chunks: list[CodeChunk],
    inherited_decorators: Optional[list[str]] = None,
    outer_start_line: Optional[int] = None,
) -> None:
    """Algorithm 1: Recursive syntax-aware chunking (TRAVERSE)."""
    # Python decorated_definition wrapper: collect decorators and descend into definition
    if node.type == "decorated_definition":
        decs = [
            _node_text(ch, source_bytes).strip()
            for ch in node.children
            if ch.type == "decorator"
        ]
        start_ln = node.start_point[0] + 1
        for ch in node.children:
            if ch.type in {"class_definition", "function_definition"}:
                _traverse_cst(
                    ch,
                    source_bytes,
                    lines,
                    file_path,
                    lang,
                    parent_scope,
                    chunks,
                    inherited_decorators=decs,
                    outer_start_line=start_ln,
                )
        return

    class_types = CLASS_NODE_TYPES.get(lang, set())
    func_types = FUNCTION_NODE_TYPES.get(lang, set())

    if node.type in class_types:
        name = _extract_name(node, source_bytes, lang)
        start_line = outer_start_line or (node.start_point[0] + 1)
        end_line = node.end_point[0] + 1
        decs = _collect_decorators(node, source_bytes, inherited_decorators or [])
        docstring = _extract_docstring(node, source_bytes, lang, lines)
        chunk_source = "\n".join(lines[start_line - 1 : end_line])

        chunks.append(
            _make_chunk(
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                chunk_type="class",
                name=name,
                parent=parent_scope,
                parameters="",
                docstring=docstring,
                source=chunk_source,
                decorators=decs,
                language=lang,
            )
        )
        new_scope = f"{parent_scope}.{name}" if parent_scope else name
        body = node.child_by_field_name("body")
        targets = body.children if body is not None else node.children
        for child in targets:
            _traverse_cst(child, source_bytes, lines, file_path, lang, new_scope, chunks)
        return

    if node.type in func_types:
        if node.type == "arrow_function" and not _is_meaningful_arrow(node):
            return
        name = _extract_name(node, source_bytes, lang)
        start_line = outer_start_line or (node.start_point[0] + 1)
        end_line = node.end_point[0] + 1
        params = _extract_parameters(node, source_bytes, lang)
        decs = _collect_decorators(node, source_bytes, inherited_decorators or [])
        docstring = _extract_docstring(node, source_bytes, lang, lines)
        chunk_source = "\n".join(lines[start_line - 1 : end_line])

        effective_parent = parent_scope
        if lang == "go" and node.type == "method_declaration" and not effective_parent:
            recv = node.child_by_field_name("receiver")
            if recv is not None:
                recv_txt = _node_text(recv, source_bytes)
                m_recv = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\)*$", recv_txt.strip())
                if m_recv:
                    effective_parent = m_recv.group(1)

        chunk_type = "method" if effective_parent else "function"

        chunks.append(
            _make_chunk(
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                chunk_type=chunk_type,
                name=name,
                parent=effective_parent,
                parameters=params,
                docstring=docstring,
                source=chunk_source,
                decorators=decs,
                language=lang,
            )
        )

        nested_scope = f"{effective_parent}.{name}" if effective_parent else name
        body = node.child_by_field_name("body")
        targets = body.children if body is not None else node.children
        for child in targets:
            _traverse_cst(child, source_bytes, lines, file_path, lang, nested_scope, chunks)
        return

    for child in node.children:
        _traverse_cst(child, source_bytes, lines, file_path, lang, parent_scope, chunks)


def split_paragraph_blocks(
    text: str,
    file_path: str,
    language: str = "text",
    max_block_lines: int = 40,
) -> list[CodeChunk]:
    """Fallback paragraph-and-block splitter cutting at top-level blank lines."""
    lines = text.splitlines()
    if not lines or not any(ln.strip() for ln in lines):
        return []

    raw_blocks: list[tuple[int, int]] = []
    block_start: Optional[int] = None
    for idx, line in enumerate(lines, start=1):
        if line.strip():
            if block_start is None:
                block_start = idx
        else:
            if block_start is not None:
                raw_blocks.append((block_start, idx - 1))
                block_start = None
    if block_start is not None:
        raw_blocks.append((block_start, len(lines)))

    # Merge tiny adjacent blocks up to max_block_lines so chunks remain coherent
    merged: list[tuple[int, int]] = []
    for s, e in raw_blocks:
        if merged and (e - merged[-1][0] + 1) <= max_block_lines:
            merged[-1] = (merged[-1][0], e)
        elif (e - s + 1) > max_block_lines:
            cur = s
            while cur <= e:
                end_cur = min(cur + max_block_lines - 1, e)
                merged.append((cur, end_cur))
                cur = end_cur + 1
        else:
            merged.append((s, e))

    chunks: list[CodeChunk] = []
    base = Path(file_path).name
    for s, e in merged:
        snippet = "\n".join(lines[s - 1 : e])
        if not snippet.strip():
            continue
        first_line = next((ln.strip() for ln in lines[s - 1 : e] if ln.strip()), "")
        name = f"{base}:{s}"
        if first_line.startswith("#"):
            heading = first_line.lstrip("# ").strip()[:48]
            if heading:
                name = heading
        chunks.append(
            _make_chunk(
                file_path=file_path,
                start_line=s,
                end_line=e,
                chunk_type="block",
                name=name,
                parent="",
                parameters="",
                docstring="",
                source=snippet,
                decorators=[],
                language=language,
            )
        )
    return chunks


def _chunk_jupyter(text: str, file_path: str) -> list[CodeChunk]:
    """Extract code cells from a .ipynb notebook and chunk them with Python Tree-sitter."""
    try:
        nb = json.loads(text)
    except json.JSONDecodeError:
        return split_paragraph_blocks(text, file_path, language="json")

    cells = nb.get("cells", [])
    chunks: list[CodeChunk] = []
    line_cursor = 1
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        raw_src = cell.get("source", "")
        cell_src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
        if not cell_src.strip():
            continue
        cell_lines = cell_src.splitlines()
        cell_chunks = chunk_source(cell_src, file_path, language="python", line_offset=line_cursor - 1)
        if not cell_chunks:
            end_ln = line_cursor + len(cell_lines) - 1
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    start_line=line_cursor,
                    end_line=end_ln,
                    chunk_type="block",
                    name=f"cell_{idx + 1}",
                    parent="",
                    parameters="",
                    docstring="",
                    source=cell_src,
                    decorators=[],
                    language="python",
                )
            )
        else:
            chunks.extend(cell_chunks)
        line_cursor += len(cell_lines) + 1
    return chunks


_FALLBACK_CODE_LANGS = {
    "ruby", "php", "csharp", "kotlin", "swift", "scala", "dart", "lua", "shell", "powershell", "sql", "r",
}

_FALLBACK_CLASS_RE = re.compile(
    r"^\s*(?:export\s+|public\s+|private\s+|protected\s+|internal\s+|open\s+|abstract\s+|final\s+|sealed\s+|partial\s+|static\s+)*"
    r"(?:class|interface|struct|enum|trait|protocol|module|record|object)\s+([A-Za-z_][A-Za-z0-9_]*)"
)

_FALLBACK_FN_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|open|override|virtual|static|async|suspend|inline|local|export|final)\s+)*"
    r"(?:def|fn|func|function|fun|sub|procedure)\s+([A-Za-z_][A-Za-z0-9_?!]*)\s*(\([^)]*\))?"
)

_FALLBACK_SQL_RE = re.compile(
    r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(TABLE|VIEW|FUNCTION|PROCEDURE|TRIGGER)\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][A-Za-z0-9_.]*)",
    re.IGNORECASE,
)

_FALLBACK_CS_METHOD_RE = re.compile(
    r"^\s*(?:public|private|protected|internal)\s+(?:static\s+|async\s+|virtual\s+|override\s+|sealed\s+)*"
    r"[A-Za-z_][A-Za-z0-9_<>\[\],\s\?]*\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))\s*(?:\{|=>|where|$)"
)


def _extract_leading_comment(lines: list[str], start_idx_0: int) -> str:
    comments: list[str] = []
    idx = start_idx_0 - 1
    while idx >= 0 and len(comments) < 8:
        ln = lines[idx].strip()
        if ln.startswith(("//", "#", "--", "*", "/*", "*/")):
            cleaned = re.sub(r"^(///?|#|-{2,}|/\*\*?|\*|\*/)\s?", "", ln)
            cleaned = re.sub(r"\*/$", "", cleaned).strip()
            if cleaned:
                comments.append(cleaned)
            idx -= 1
        elif not ln:
            break
        else:
            break
    comments.reverse()
    return " ".join(comments)


def _chunk_structured_fallback(text: str, file_path: str, language: str) -> list[CodeChunk]:
    """Symbol-aware fallback chunker for Ruby, PHP, C#, Kotlin, Swift, Scala, Dart, Lua, Shell, SQL, etc."""
    lines = text.splitlines()
    if not lines:
        return []

    markers: list[tuple[int, str, str, str, str]] = []  # (line_1idx, kind, name, params, parent)
    current_class = ""
    class_indent = -1

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "#", "--", "/*", "*")):
            continue
        indent = len(line) - len(line.lstrip())
        if current_class and indent <= class_indent and stripped not in {"{", "}", "end"}:
            if not re.match(r"^(public|private|protected|internal|def|fun|func|fn|function|override)\b", stripped):
                current_class = ""
                class_indent = -1

        m_cls = _FALLBACK_CLASS_RE.match(line)
        if m_cls:
            cname = m_cls.group(1)
            markers.append((idx, "class", cname, "", ""))
            current_class = cname
            class_indent = indent
            continue

        m_sql = _FALLBACK_SQL_RE.match(line)
        if language == "sql" and m_sql:
            kind = "class" if m_sql.group(1).upper() in {"TABLE", "VIEW"} else "function"
            markers.append((idx, kind, m_sql.group(2), "", ""))
            continue

        m_fn = _FALLBACK_FN_RE.match(line)
        if m_fn:
            fname = m_fn.group(1)
            params = (m_fn.group(2) or "").strip()
            parent = current_class if (current_class and indent > class_indent) else ""
            markers.append((idx, "method" if parent else "function", fname, params, parent))
            continue

        if language in {"csharp", "java", "dart"}:
            m_cs = _FALLBACK_CS_METHOD_RE.match(line)
            if m_cs and m_cs.group(1) not in {"if", "for", "while", "switch", "catch", "using", "return"}:
                fname = m_cs.group(1)
                params = (m_cs.group(2) or "").strip()
                parent = current_class if (current_class and indent > class_indent) else ""
                markers.append((idx, "method" if parent else "function", fname, params, parent))

    if not markers:
        return split_paragraph_blocks(text, file_path, language=language)

    chunks: list[CodeChunk] = []
    # Include top preamble (imports/constants) if > 0 non-empty lines before first marker
    first_ln = markers[0][0]
    if first_ln > 1:
        pre = "\n".join(lines[: first_ln - 1])
        if pre.strip():
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    start_line=1,
                    end_line=first_ln - 1,
                    chunk_type="block",
                    name=f"{Path(file_path).name}:1",
                    parent="",
                    parameters="",
                    docstring="",
                    source=pre,
                    decorators=[],
                    language=language,
                )
            )

    for i, (s_ln, kind, name, params, parent) in enumerate(markers):
        next_ln = markers[i + 1][0] - 1 if i + 1 < len(markers) else len(lines)
        # Trim trailing blank lines
        e_ln = max(s_ln, next_ln)
        while e_ln > s_ln and not lines[e_ln - 1].strip():
            e_ln -= 1
        src = "\n".join(lines[s_ln - 1 : e_ln])
        doc = _extract_leading_comment(lines, s_ln - 1)
        chunks.append(
            _make_chunk(
                file_path=file_path,
                start_line=s_ln,
                end_line=e_ln,
                chunk_type=kind,
                name=name,
                parent=parent,
                parameters=params,
                docstring=doc,
                source=src,
                decorators=[],
                language=language,
            )
        )
    return chunks


def _chunk_sfc(text: str, file_path: str, language: str) -> list[CodeChunk]:
    """Chunk .vue / .svelte single-file components by extracting <script> for JS/TS AST parsing."""
    lines = text.splitlines()
    chunks: list[CodeChunk] = []
    m = re.search(r"<script(?P<attrs>[^>]*)>(?P<body>[\s\S]*?)</script>", text, re.IGNORECASE)
    if m:
        attrs = m.group("attrs") or ""
        script_lang = "typescript" if ("ts" in attrs.lower()) else "javascript"
        body = m.group("body")
        start_offset = text[: m.start("body")].count("\n")
        script_chunks = chunk_source(body, file_path, language=script_lang, line_offset=start_offset)
        chunks.extend(script_chunks)
    if not chunks:
        return split_paragraph_blocks(text, file_path, language=language)
    # Also include template/style summary if script didn't cover the file
    chunks.extend(split_paragraph_blocks(text, file_path, language=language, max_block_lines=60))
    return chunks


def chunk_source(
    text: str,
    file_path: str,
    language: Optional[str] = None,
    line_offset: int = 0,
) -> list[CodeChunk]:
    """Chunk a single source string into syntax-aware CodeChunks."""
    ext = Path(file_path).suffix.lower()
    if ext == ".ipynb" and language is None:
        return _chunk_jupyter(text, file_path)

    lang = language or EXT_TO_LANG.get(ext)
    if lang is None:
        fb_lang = EXT_TO_FALLBACK_LANG.get(ext)
        if fb_lang is None:
            bname = Path(file_path).name.lower()
            if bname == "dockerfile":
                fb_lang = "dockerfile"
            elif bname == "makefile":
                fb_lang = "makefile"
            else:
                fb_lang = ext.lstrip(".") or "text"
        if fb_lang in {"vue", "svelte"}:
            return _chunk_sfc(text, file_path, fb_lang)
        if fb_lang in _FALLBACK_CODE_LANGS:
            return _chunk_structured_fallback(text, file_path, fb_lang)
        return split_paragraph_blocks(text, file_path, language=fb_lang)

    parser = get_ts_parser(lang)
    if parser is None:
        return _chunk_structured_fallback(text, file_path, lang)

    source_bytes = text.encode("utf-8")
    tree = parser.parse(source_bytes)
    lines = text.splitlines()
    chunks: list[CodeChunk] = []
    _traverse_cst(tree.root_node, source_bytes, lines, file_path, lang, "", chunks)

    if line_offset:
        adjusted: list[CodeChunk] = []
        for ch in chunks:
            adjusted.append(
                _make_chunk(
                    file_path=ch.file,
                    start_line=ch.start_line + line_offset,
                    end_line=ch.end_line + line_offset,
                    chunk_type=ch.type,
                    name=ch.name,
                    parent=ch.parent,
                    parameters=ch.parameters,
                    docstring=ch.docstring,
                    source=ch.source,
                    decorators=ch.decorators,
                    language=ch.language,
                )
            )
        chunks = adjusted

    if not chunks and line_offset == 0:
        return split_paragraph_blocks(text, file_path, language=lang)
    return chunks


def chunk_repository(scan_dir: Path, files: list[str]) -> list[CodeChunk]:
    """Parse and chunk all walked files in a repository."""
    all_chunks: list[CodeChunk] = []
    for rel_path in files:
        fpath = scan_dir / rel_path
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        all_chunks.extend(chunk_source(text, rel_path))
    return all_chunks
