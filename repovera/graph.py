"""Code dependency knowledge graph, two-pass AST visitor, and blast radius (Section III-G)."""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Optional

import networkx as nx
from tree_sitter import Node

from repovera.chunker import CodeChunk, EXT_TO_LANG, get_ts_parser

BLAST_RADIUS_DEPTH = 5

# Common builtins / container methods that should map to ext:: rather than accidental repo collisions
STDLIB_BUILTINS = {
    "print", "len", "str", "int", "float", "bool", "list", "dict", "set", "tuple",
    "range", "enumerate", "zip", "map", "filter", "sorted", "reversed", "sum", "min", "max",
    "any", "all", "abs", "round", "isinstance", "issubclass", "hasattr", "getattr", "setattr",
    "open", "type", "super", "object", "repr", "id", "hash", "iter", "next", "callable",
    "append", "extend", "insert", "pop", "remove", "clear", "copy", "update", "get",
    "keys", "values", "items", "split", "rsplit", "join", "strip", "lstrip", "rstrip",
    "lower", "upper", "replace", "startswith", "endswith", "find", "format", "encode", "decode",
    "add", "discard", "read", "write", "close", "flush", "sleep", "time",
    "ValueError", "TypeError", "KeyError", "RuntimeError", "Exception", "OSError",
    "console.log", "push", "forEach", "toString",
}


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def make_file_node_id(rel_path: str) -> str:
    return f"file::{rel_path}"


def make_sym_node_id(rel_path: str, qualified_name: str) -> str:
    return f"sym::{rel_path}::{qualified_name}"


class CodeGraph:
    """Directed property graph G = (V, E) over files, classes, functions, methods, modules."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self.chunks_by_id: dict[str, CodeChunk] = {}
        self.chunk_by_node: dict[str, CodeChunk] = {}
        self.node_by_chunk: dict[str, str] = {}

        # Resolution indices
        self.file_symbols: dict[str, dict[str, str]] = defaultdict(dict)
        self.class_methods: dict[str, dict[str, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
        self.class_bases: dict[str, list[str]] = defaultdict(list)  # class node_id -> base names
        self.repo_symbols: dict[str, list[str]] = defaultdict(list)
        self.repo_qualified: dict[str, list[str]] = defaultdict(list)
        self.module_to_file: dict[str, str] = {}

    @classmethod
    def build(
        cls,
        scan_dir: Path,
        files: list[str],
        chunks: list[CodeChunk],
    ) -> "CodeGraph":
        cg = cls()
        cg._pass1_register_nodes(files, chunks)
        cg._pass2_extract_relations(scan_dir, files)
        return cg

    def _pass1_register_nodes(self, files: list[str], chunks: list[CodeChunk]) -> None:
        """Pass 1: register file, class, function, method nodes and CONTAINS edges."""
        for rel in files:
            fnode = make_file_node_id(rel)
            self.graph.add_node(
                fnode,
                kind="file",
                name=rel,
                qualified_name=rel,
                file=rel,
                start_line=1,
                end_line=1,
            )
            # Map python/js module dotted names to file path
            no_ext = rel.rsplit(".", 1)[0]
            dotted = no_ext.replace("/", ".")
            self.module_to_file[dotted] = rel
            if dotted.endswith(".__init__"):
                self.module_to_file[dotted[: -len(".__init__")]] = rel
            if dotted.startswith("src."):
                self.module_to_file[dotted[4:]] = rel
            stem = Path(rel).stem
            if stem != "__init__" and stem not in self.module_to_file:
                self.module_to_file[stem] = rel

        # Register symbol nodes from syntax chunks
        for ch in chunks:
            self.chunks_by_id[ch.id] = ch
            if ch.type == "block":
                continue

            fnode = make_file_node_id(ch.file)
            qname = ch.qualified_name
            snode = make_sym_node_id(ch.file, qname)
            self.graph.add_node(
                snode,
                kind=ch.type,
                name=ch.name,
                qualified_name=qname,
                parent=ch.parent,
                file=ch.file,
                start_line=ch.start_line,
                end_line=ch.end_line,
                chunk_id=ch.id,
                docstring=ch.docstring,
            )
            self.chunk_by_node[snode] = ch
            self.node_by_chunk[ch.id] = snode

            self.file_symbols[ch.file][ch.name] = snode
            self.file_symbols[ch.file][qname] = snode
            self.repo_symbols[ch.name].append(snode)
            self.repo_qualified[qname].append(snode)
            if ch.parent:
                self.class_methods[ch.file][ch.parent][ch.name] = snode

            # CONTAINS edge
            parent_node = fnode
            if ch.parent:
                cand_parent = make_sym_node_id(ch.file, ch.parent)
                if cand_parent in self.graph:
                    parent_node = cand_parent
            self.graph.add_edge(parent_node, snode, type="CONTAINS")

    def _pass2_extract_relations(self, scan_dir: Path, files: list[str]) -> None:
        """Pass 2: extract IMPORTS, INHERITS, and CALLS edges across all repository files."""
        chunks_by_file: dict[str, list[CodeChunk]] = defaultdict(list)
        for ch in self.chunks_by_id.values():
            chunks_by_file[ch.file].append(ch)

        for rel in files:
            ext = Path(rel).suffix.lower()
            lang = EXT_TO_LANG.get(ext)
            fpath = scan_dir / rel
            if lang is not None:
                parser = get_ts_parser(lang)
                if parser is not None:
                    try:
                        text = fpath.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    source_bytes = text.encode("utf-8")
                    tree = parser.parse(source_bytes)
                    if lang == "python":
                        self._visit_python_file(tree.root_node, source_bytes, rel)
                    else:
                        self._visit_generic_file(tree.root_node, source_bytes, rel, lang)
                    continue

            # Fallback regex relation extraction for Ruby, PHP, C#, Kotlin, Swift, Dart, Lua, Shell, SQL, Vue/Svelte, etc.
            file_chunks = chunks_by_file.get(rel, [])
            if file_chunks:
                self._visit_fallback_chunks(rel, file_chunks)

    def _ensure_module_node(self, mod_name: str) -> str:
        if mod_name in self.module_to_file:
            return make_file_node_id(self.module_to_file[mod_name])
        mnode = f"mod::{mod_name}"
        if mnode not in self.graph:
            self.graph.add_node(mnode, kind="module", name=mod_name, qualified_name=mod_name, file="")
        return mnode

    def _ensure_ext_node(self, name: str) -> str:
        enode = f"ext::{name}"
        if enode not in self.graph:
            self.graph.add_node(enode, kind="external", name=name, qualified_name=name, file="")
        return enode

    def _visit_python_file(self, root: Node, source_bytes: bytes, rel_path: str) -> None:
        fnode = make_file_node_id(rel_path)
        imported_symbols: dict[str, str] = {}   # local_alias -> target node_id
        imported_modules: dict[str, str] = {}   # local_alias -> target file_path

        def record_import(mod_name: str, sym_name: Optional[str], alias: Optional[str]) -> None:
            local = alias or sym_name or mod_name.split(".")[0]
            target_file = self.module_to_file.get(mod_name)
            if target_file is None and "." in mod_name:
                # try suffix match
                for k, v in self.module_to_file.items():
                    if k.endswith("." + mod_name) or mod_name.endswith("." + k):
                        target_file = v
                        break
            target_node = make_file_node_id(target_file) if target_file else self._ensure_module_node(mod_name)
            self.graph.add_edge(fnode, target_node, type="IMPORTS")
            if target_file:
                if sym_name:
                    sym_node = self.file_symbols.get(target_file, {}).get(sym_name)
                    if sym_node:
                        imported_symbols[local] = sym_node
                    else:
                        imported_modules[local] = target_file
                else:
                    imported_modules[local] = target_file

        # First collect imports at any level in the file
        def collect_imports(n: Node) -> None:
            if n.type == "import_statement":
                for ch in n.children:
                    if ch.type == "dotted_name":
                        mod = _node_text(ch, source_bytes)
                        record_import(mod, None, None)
                    elif ch.type == "aliased_import":
                        name_n = ch.child_by_field_name("name")
                        alias_n = ch.child_by_field_name("alias")
                        if name_n:
                            record_import(
                                _node_text(name_n, source_bytes),
                                None,
                                _node_text(alias_n, source_bytes) if alias_n else None,
                            )
            elif n.type == "import_from_statement":
                mod_n = n.child_by_field_name("module_name")
                mod_name = _node_text(mod_n, source_bytes).lstrip(".") if mod_n else ""
                seen_import_kw = False
                for ch in n.children:
                    if ch.type == "import":
                        seen_import_kw = True
                        continue
                    if not seen_import_kw:
                        continue
                    if ch.type == "dotted_name":
                        sym = _node_text(ch, source_bytes)
                        record_import(mod_name, sym, None)
                    elif ch.type == "aliased_import":
                        name_n = ch.child_by_field_name("name")
                        alias_n = ch.child_by_field_name("alias")
                        if name_n:
                            record_import(
                                mod_name,
                                _node_text(name_n, source_bytes),
                                _node_text(alias_n, source_bytes) if alias_n else None,
                            )
            for ch in n.children:
                collect_imports(ch)

        collect_imports(root)

        # Track variable/attribute -> class name mappings per scope for obj.method() resolution
        file_var_types: dict[str, str] = {}

        def resolve_type_to_class_node(type_name: str) -> Optional[str]:
            if not type_name:
                return None
            clean = type_name.split("[", 1)[0].strip()
            if clean in self.file_symbols.get(rel_path, {}):
                return self.file_symbols[rel_path][clean]
            if clean in imported_symbols:
                return imported_symbols[clean]
            cands = self.repo_symbols.get(clean, [])
            for c in cands:
                if self.graph.nodes[c].get("kind") == "class":
                    return c
            return cands[0] if cands else None

        def resolve_call(
            call_node: Node,
            enclosing_class: str,
            local_var_types: dict[str, str],
        ) -> str:
            fn_node = call_node.child_by_field_name("function")
            if fn_node is None:
                return self._ensure_ext_node("<unknown>")
            fn_text = _node_text(fn_node, source_bytes).strip()

            # Attribute call: obj.method(...)
            if fn_node.type == "attribute":
                obj_n = fn_node.child_by_field_name("object")
                attr_n = fn_node.child_by_field_name("attribute")
                obj_text = _node_text(obj_n, source_bytes).strip() if obj_n else ""
                attr_name = _node_text(attr_n, source_bytes).strip() if attr_n else ""

                # 1) self.method() -> sibling method (or inherited class method)
                if obj_text == "self" and enclosing_class:
                    sib = self.class_methods.get(rel_path, {}).get(enclosing_class, {}).get(attr_name)
                    if sib:
                        return sib
                    # Check base classes
                    cls_node_id = make_sym_node_id(rel_path, enclosing_class)
                    for base_name in self.class_bases.get(cls_node_id, []):
                        b_node = resolve_type_to_class_node(base_name)
                        if b_node:
                            b_file = self.graph.nodes[b_node].get("file", "")
                            b_cls = self.graph.nodes[b_node].get("name", "")
                            b_meth = self.class_methods.get(b_file, {}).get(b_cls, {}).get(attr_name)
                            if b_meth:
                                return b_meth

                # 1b) self.attr.method() or var.method() via tracked type hints / instantiations
                var_type = local_var_types.get(obj_text) or file_var_types.get(obj_text)
                if var_type:
                    cls_node = resolve_type_to_class_node(var_type)
                    if cls_node:
                        c_file = self.graph.nodes[cls_node].get("file", "")
                        c_name = self.graph.nodes[cls_node].get("name", "")
                        meth = self.class_methods.get(c_file, {}).get(c_name, {}).get(attr_name)
                        if meth:
                            return meth

                # 3) module.func() via import
                if obj_text in imported_modules:
                    t_file = imported_modules[obj_text]
                    sym = self.file_symbols.get(t_file, {}).get(attr_name)
                    if sym:
                        return sym

                # Direct Class.method()
                if obj_text in self.file_symbols.get(rel_path, {}):
                    meth = self.class_methods.get(rel_path, {}).get(obj_text, {}).get(attr_name)
                    if meth:
                        return meth
                if obj_text in imported_symbols:
                    imp_node = imported_symbols[obj_text]
                    imp_file = self.graph.nodes[imp_node].get("file", "")
                    imp_name = self.graph.nodes[imp_node].get("name", "")
                    meth = self.class_methods.get(imp_file, {}).get(imp_name, {}).get(attr_name)
                    if meth:
                        return meth

                # 4) Repo-wide method match if not a stdlib builtin
                if attr_name and attr_name not in STDLIB_BUILTINS:
                    # Prefer methods on imported classes
                    for sym_node in imported_symbols.values():
                        s_file = self.graph.nodes[sym_node].get("file", "")
                        s_name = self.graph.nodes[sym_node].get("name", "")
                        meth = self.class_methods.get(s_file, {}).get(s_name, {}).get(attr_name)
                        if meth:
                            return meth
                    cands = self.repo_symbols.get(attr_name, [])
                    if len(cands) == 1:
                        return cands[0]

                # 5) Unresolved -> ext::
                return self._ensure_ext_node(fn_text)

            # Unqualified call: foo(...)
            # 2) Same file
            if fn_text in self.file_symbols.get(rel_path, {}):
                return self.file_symbols[rel_path][fn_text]
            # 3) Imported symbol
            if fn_text in imported_symbols:
                return imported_symbols[fn_text]
            # 4) Repo-wide symbol index (skip stdlib)
            if fn_text not in STDLIB_BUILTINS and fn_text in self.repo_symbols:
                cands = self.repo_symbols[fn_text]
                if cands:
                    return cands[0]
            # 5) External synthetic node
            return self._ensure_ext_node(fn_text)

        def collect_type_hints(node: Node, target_map: dict[str, str], is_class_scope: bool = False) -> None:
            """Extract parameter annotations and simple self.x = Class() / self.x = x assignments."""
            if node.type == "typed_parameter":
                ident = None
                type_n = node.child_by_field_name("type")
                for ch in node.children:
                    if ch.type == "identifier":
                        ident = _node_text(ch, source_bytes)
                        break
                if ident and type_n:
                    target_map[ident] = _node_text(type_n, source_bytes).strip()
            elif node.type == "typed_default_parameter":
                name_n = node.child_by_field_name("name")
                type_n = node.child_by_field_name("type")
                if name_n and type_n:
                    target_map[_node_text(name_n, source_bytes)] = _node_text(type_n, source_bytes).strip()
            elif node.type == "assignment":
                left = node.child_by_field_name("left")
                right = node.child_by_field_name("right")
                if left and right:
                    l_txt = _node_text(left, source_bytes).strip()
                    r_txt = _node_text(right, source_bytes).strip()
                    if right.type == "call":
                        cal = right.child_by_field_name("function")
                        if cal:
                            target_map[l_txt] = _node_text(cal, source_bytes).strip()
                    elif r_txt in target_map:
                        target_map[l_txt] = target_map[r_txt]

        def visit_scope(
            node: Node,
            current_scope_node: str,
            enclosing_class: str,
            enclosing_fn: str,
            var_types: dict[str, str],
        ) -> None:
            if node.type == "class_definition":
                name_n = node.child_by_field_name("name")
                cls_name = _node_text(name_n, source_bytes) if name_n else ""
                cls_qname = f"{enclosing_class}.{cls_name}" if enclosing_class else cls_name
                cls_node = make_sym_node_id(rel_path, cls_qname)
                if cls_node not in self.graph:
                    cls_node = current_scope_node

                # Extract INHERITS edges
                supers = node.child_by_field_name("superclasses")
                if supers is not None:
                    for ch in supers.children:
                        if ch.type in {"identifier", "attribute"}:
                            base_name = _node_text(ch, source_bytes).strip()
                            self.class_bases[cls_node].append(base_name)
                            base_node = resolve_type_to_class_node(base_name) or self._ensure_ext_node(base_name)
                            self.graph.add_edge(cls_node, base_node, type="INHERITS")

                cls_vars = dict(var_types)
                body = node.child_by_field_name("body")
                if body:
                    for ch in body.children:
                        visit_scope(ch, cls_node, cls_qname, "", cls_vars)
                return

            if node.type == "function_definition":
                name_n = node.child_by_field_name("name")
                fn_name = _node_text(name_n, source_bytes) if name_n else ""
                if enclosing_fn:
                    fn_qname = f"{enclosing_fn}.{fn_name}"
                elif enclosing_class:
                    fn_qname = f"{enclosing_class}.{fn_name}"
                else:
                    fn_qname = fn_name
                fn_node = make_sym_node_id(rel_path, fn_qname)
                if fn_node not in self.graph:
                    fn_node = current_scope_node

                fn_vars = dict(var_types)
                params = node.child_by_field_name("parameters")
                if params:
                    for ch in params.children:
                        collect_type_hints(ch, fn_vars)
                # Propagate self.x = param assignments from __init__ to class var_types
                body = node.child_by_field_name("body")
                if body:
                    for ch in body.children:
                        if ch.type == "expression_statement":
                            for sub in ch.children:
                                collect_type_hints(sub, fn_vars)
                    if fn_name == "__init__" and enclosing_class:
                        for k, v in fn_vars.items():
                            if k.startswith("self."):
                                var_types[k] = v
                    for ch in body.children:
                        visit_scope(ch, fn_node, enclosing_class, fn_qname, fn_vars)
                return

            if node.type == "call":
                callee_node = resolve_call(node, enclosing_class, var_types)
                call_line = node.start_point[0] + 1
                self.graph.add_edge(current_scope_node, callee_node, type="CALLS", line=call_line)

            for ch in node.children:
                visit_scope(ch, current_scope_node, enclosing_class, enclosing_fn, var_types)

        visit_scope(root, fnode, "", "", file_var_types)

    def _visit_generic_file(self, root: Node, source_bytes: bytes, rel_path: str, lang: str) -> None:
        """Two-pass call/import/inheritance extraction for JS/TS/Go/Java/C/C++/Rust."""
        fnode = make_file_node_id(rel_path)
        call_types = {"call_expression", "method_invocation"}
        class_types = {
            "class_declaration", "interface_declaration",
            "class_specifier", "struct_specifier",
            "struct_item", "trait_item", "impl_item", "type_spec",
        }
        fn_types = {
            "function_declaration", "method_definition", "method_declaration",
            "constructor_declaration", "function_definition", "function_item", "arrow_function",
        }
        import_types = {
            "import_statement", "import_declaration", "import_spec",
            "use_declaration", "preproc_include",
        }

        def record_import_target(raw_mod: str) -> None:
            clean = raw_mod.strip().strip("\"'<>")
            if not clean:
                return
            norm_rel = clean.lstrip("./")
            target_file = None
            for f_cand in self.module_to_file.values():
                if f_cand.endswith(norm_rel) or f_cand.rsplit(".", 1)[0].endswith(norm_rel.replace(".", "/")):
                    target_file = f_cand
                    break
            target_node = make_file_node_id(target_file) if target_file else self._ensure_module_node(clean)
            self.graph.add_edge(fnode, target_node, type="IMPORTS")

        def resolve_class_or_ext(name: str) -> str:
            cands = self.repo_symbols.get(name, [])
            for c in cands:
                if self.graph.nodes[c].get("kind") == "class":
                    return c
            return cands[0] if cands else self._ensure_ext_node(name)

        def walk(node: Node, current_scope: str, scope_prefix: str) -> None:
            if node.type in import_types:
                txt = _node_text(node, source_bytes)
                if lang in {"javascript", "typescript", "tsx"}:
                    m = re.search(r"""from\s+['"]([^'"]+)['"]|import\s+['"]([^'"]+)['"]""", txt)
                    if m:
                        record_import_target(m.group(1) or m.group(2))
                elif lang == "go":
                    m = re.search(r'"([^"]+)"', txt)
                    if m:
                        record_import_target(m.group(1))
                elif lang == "java":
                    m = re.search(r"import\s+(?:static\s+)?([A-Za-z0-9_.*]+)", txt)
                    if m:
                        record_import_target(m.group(1))
                elif lang == "rust":
                    m = re.search(r"use\s+([A-Za-z0-9_:]+)", txt)
                    if m:
                        record_import_target(m.group(1).replace("::", "."))
                elif lang in {"c", "cpp"}:
                    m = re.search(r'#include\s+[<"]([^>"]+)[>"]', txt)
                    if m:
                        record_import_target(m.group(1))

            if node.type in class_types:
                cname = ""
                if lang == "rust" and node.type == "impl_item":
                    type_n = node.child_by_field_name("type")
                    trait_n = node.child_by_field_name("trait")
                    tname = _node_text(type_n, source_bytes).strip() if type_n else ""
                    trname = _node_text(trait_n, source_bytes).strip() if trait_n else ""
                    cname = f"{trname} for {tname}" if (trname and tname) else tname
                    if trname and tname:
                        t_node = resolve_class_or_ext(tname)
                        tr_node = resolve_class_or_ext(trname)
                        if t_node != tr_node:
                            self.graph.add_edge(t_node, tr_node, type="INHERITS")
                else:
                    name_n = node.child_by_field_name("name")
                    cname = _node_text(name_n, source_bytes).strip() if name_n else ""

                qname = f"{scope_prefix}.{cname}" if scope_prefix and cname else cname
                snode = make_sym_node_id(rel_path, qname)
                if snode not in self.graph:
                    snode = current_scope

                # Extract inheritance for JS/TS/Java/C++
                for ch in node.children:
                    if ch.type in {"class_heritage", "superclass", "super_interfaces", "base_class_clause"}:
                        for b_tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", _node_text(ch, source_bytes)):
                            if b_tok not in {"extends", "implements", "public", "private", "protected", "virtual"}:
                                self.graph.add_edge(snode, resolve_class_or_ext(b_tok), type="INHERITS")

                for ch in node.children:
                    walk(ch, snode, qname)
                return

            if node.type in fn_types:
                fname = ""
                eff_prefix = scope_prefix
                name_n = node.child_by_field_name("name")
                if name_n is not None:
                    fname = _node_text(name_n, source_bytes).strip()
                elif lang in {"c", "cpp"} and node.type == "function_definition":
                    decl = node.child_by_field_name("declarator")
                    while decl is not None:
                        if decl.type in {"identifier", "field_identifier", "qualified_identifier"}:
                            fname = _node_text(decl, source_bytes).strip()
                            break
                        inner = decl.child_by_field_name("declarator")
                        if inner is None:
                            for ch in decl.children:
                                if ch.type in {"identifier", "field_identifier", "qualified_identifier"}:
                                    fname = _node_text(ch, source_bytes).strip()
                                    break
                            break
                        decl = inner
                elif node.type == "arrow_function" and node.parent is not None:
                    p = node.parent
                    for fld in ("name", "key", "left"):
                        n = p.child_by_field_name(fld)
                        if n is not None:
                            fname = _node_text(n, source_bytes).strip()
                            break

                if lang == "go" and node.type == "method_declaration" and not eff_prefix:
                    recv = node.child_by_field_name("receiver")
                    if recv is not None:
                        m_recv = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\)*$", _node_text(recv, source_bytes).strip())
                        if m_recv:
                            eff_prefix = m_recv.group(1)

                qname = f"{eff_prefix}.{fname}" if eff_prefix and fname else fname
                snode = make_sym_node_id(rel_path, qname)
                if snode not in self.graph:
                    snode = current_scope
                for ch in node.children:
                    walk(ch, snode, qname)
                return

            if node.type in call_types:
                fn_n = node.child_by_field_name("function") or node.child_by_field_name("name")
                if fn_n:
                    raw = _node_text(fn_n, source_bytes).strip()
                    if raw in {"require"} and lang in {"javascript", "typescript", "tsx"}:
                        m_req = re.search(r"""['"]([^'"]+)['"]""", _node_text(node, source_bytes))
                        if m_req:
                            record_import_target(m_req.group(1))
                    short = raw.split(".")[-1].split("::")[-1]
                    target: Optional[str] = None
                    if short in self.file_symbols.get(rel_path, {}):
                        target = self.file_symbols[rel_path][short]
                    elif short not in STDLIB_BUILTINS and short in self.repo_symbols:
                        target = self.repo_symbols[short][0]
                    else:
                        target = self._ensure_ext_node(raw)
                    self.graph.add_edge(current_scope, target, type="CALLS", line=node.start_point[0] + 1)

            if lang in {"javascript", "typescript", "tsx"} and node.type in {"jsx_self_closing_element", "jsx_opening_element"}:
                tag_n = node.child_by_field_name("name")
                if tag_n is not None:
                    tag_name = _node_text(tag_n, source_bytes).strip()
                    if tag_name and tag_name[0].isupper() and tag_name in self.repo_symbols:
                        t_node = self.repo_symbols[tag_name][0]
                        if t_node != current_scope:
                            self.graph.add_edge(current_scope, t_node, type="CALLS", line=node.start_point[0] + 1)

            for ch in node.children:
                walk(ch, current_scope, scope_prefix)

        walk(root, fnode, "")

    def _visit_fallback_chunks(self, rel_path: str, file_chunks: list[CodeChunk]) -> None:
        """Extract IMPORTS, INHERITS, and CALLS edges for non-Tree-sitter languages via chunk scan."""
        fnode = make_file_node_id(rel_path)
        for ch in file_chunks:
            src = ch.source or ""
            snode = self.node_by_chunk.get(ch.id, fnode)

            # Import / using / require lines
            for m in re.finditer(r"^\s*(?:import|using|require|require_relative|include|use|source)\s+([^\s;'\"]+)", src, re.MULTILINE):
                mod = m.group(1).strip("\"'<>")
                if mod:
                    target_file = self.module_to_file.get(mod)
                    t_node = make_file_node_id(target_file) if target_file else self._ensure_module_node(mod)
                    self.graph.add_edge(fnode, t_node, type="IMPORTS")

            # Class inheritance
            if ch.type == "class":
                first_ln = src.splitlines()[0] if src else ""
                m_inh = re.search(r"(?:extends|implements|:|<)\s+([A-Za-z_][A-Za-z0-9_,\s]+)", first_ln)
                if m_inh:
                    for base in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", m_inh.group(1)):
                        if base != ch.name and base in self.repo_symbols:
                            self.graph.add_edge(snode, self.repo_symbols[base][0], type="INHERITS")

            # Function/method calls
            for idx, ln in enumerate(src.splitlines(), start=ch.start_line):
                for m_call in re.finditer(r"([A-Za-z_][A-Za-z0-9_.]*)\s*\(", ln):
                    raw = m_call.group(1)
                    short = raw.split(".")[-1]
                    if short == ch.name or short in {"if", "for", "while", "switch", "catch", "def", "fn", "func", "function", "fun"}:
                        continue
                    if short in self.file_symbols.get(rel_path, {}):
                        t_node = self.file_symbols[rel_path][short]
                        if t_node != snode:
                            self.graph.add_edge(snode, t_node, type="CALLS", line=idx)
                    elif short not in STDLIB_BUILTINS and short in self.repo_symbols:
                        t_node = self.repo_symbols[short][0]
                        if t_node != snode:
                            self.graph.add_edge(snode, t_node, type="CALLS", line=idx)

    def resolve_symbol(self, symbol: str) -> Optional[str]:
        """Resolve a user-supplied symbol string (node id, Class.method, name, file::name) to a graph node id."""
        s = (symbol or "").strip()
        if not s:
            return None
        if s in self.graph:
            return s

        # Try exact qualified name match (e.g. TokenService.verify_token)
        if s in self.repo_qualified:
            cands = self.repo_qualified[s]
            return cands[0]

        # Try short name match
        if s in self.repo_symbols:
            cands = self.repo_symbols[s]
            # Prefer non-external node with highest in-degree
            return max(cands, key=lambda n: self.symbol_indegree(n))

        # Case-insensitive or suffix match
        s_low = s.lower()
        for qname, cands in self.repo_qualified.items():
            if qname.lower() == s_low:
                return cands[0]
        for n, data in self.graph.nodes(data=True):
            if data.get("qualified_name", "").lower() == s_low or data.get("name", "").lower() == s_low:
                return n
        for n, data in self.graph.nodes(data=True):
            qn = data.get("qualified_name", "").lower()
            if s_low in qn and data.get("kind") not in {"file", "external"}:
                return n
        return None

    def symbol_indegree(self, node_id: str) -> int:
        """Eq. 7: InDeg(v) = |{u : (u, v) in E_calls U E_inherits}|."""
        if node_id not in self.graph:
            return 0
        return sum(
            1
            for _, _, d in self.graph.in_edges(node_id, data=True)
            if d.get("type") in {"CALLS", "INHERITS"}
        )

    def chunk_indegrees(self) -> dict[str, int]:
        """Map chunk_id -> Eq. 7 in-degree for RRF fusion."""
        out: dict[str, int] = {}
        for cid, node_id in self.node_by_chunk.items():
            out[cid] = self.symbol_indegree(node_id)
        return out

    def most_called_symbol(self) -> Optional[str]:
        """Return node_id of the internal symbol with highest CALLS/INHERITS in-degree."""
        best_node: Optional[str] = None
        best_deg = -1
        for n, data in self.graph.nodes(data=True):
            if data.get("kind") in {"file", "module", "external"}:
                continue
            deg = self.symbol_indegree(n)
            if deg > best_deg:
                best_deg = deg
                best_node = n
        return best_node

    def _node_info(self, node_id: str) -> dict[str, Any]:
        data = self.graph.nodes.get(node_id, {})
        file_p = data.get("file", "")
        s_line = data.get("start_line")
        e_line = data.get("end_line")
        citation = f"[{file_p}:{s_line}-{e_line}]" if file_p and s_line and e_line else None
        return {
            "id": node_id,
            "kind": data.get("kind", "unknown"),
            "name": data.get("name", node_id),
            "qualified_name": data.get("qualified_name", node_id),
            "file": file_p,
            "start_line": s_line,
            "end_line": e_line,
            "chunk_id": data.get("chunk_id"),
            "citation": citation,
        }

    def get_callers(self, symbol: str) -> dict[str, Any]:
        """Return incoming CALLS edges (upstream callers and call sites)."""
        node_id = self.resolve_symbol(symbol)
        if not node_id:
            return {"found": False, "symbol": symbol, "callers": []}
        callers = []
        for u, _, d in self.graph.in_edges(node_id, data=True):
            if d.get("type") == "CALLS":
                info = self._node_info(u)
                info["call_line"] = d.get("line")
                callers.append(info)
        return {"found": True, "target": self._node_info(node_id), "callers": callers}

    def get_callees(self, symbol: str) -> dict[str, Any]:
        """Return outgoing CALLS edges (functions/methods invoked by symbol)."""
        node_id = self.resolve_symbol(symbol)
        if not node_id:
            return {"found": False, "symbol": symbol, "callees": []}
        callees = []
        for _, v, d in self.graph.out_edges(node_id, data=True):
            if d.get("type") == "CALLS":
                info = self._node_info(v)
                info["call_line"] = d.get("line")
                callees.append(info)
        return {"found": True, "source": self._node_info(node_id), "callees": callees}

    def blast_radius(self, symbol: str, max_depth: int = BLAST_RADIUS_DEPTH) -> dict[str, Any]:
        """Algorithm 2: Transitive upstream impact BFS up to depth max_depth."""
        target = self.resolve_symbol(symbol)
        if not target:
            return {"found": False, "symbol": symbol, "impacted_count": 0, "tiers": {}}

        visited = {target}
        frontier = {target}
        tiers: dict[int, list[dict[str, Any]]] = {}

        for depth in range(1, max_depth + 1):
            nxt: set[str] = set()
            tier_entries: list[dict[str, Any]] = []
            for v in sorted(frontier):
                for u, _, d in self.graph.in_edges(v, data=True):
                    etype = d.get("type")
                    if etype not in {"CALLS", "INHERITS", "CONTAINS"}:
                        continue
                    if u not in visited:
                        visited.add(u)
                        nxt.add(u)
                        if self.graph.nodes[u].get("kind") != "file":
                            tier_entries.append(
                                {
                                    "node": self._node_info(u),
                                    "edge_type": etype,
                                    "via": self._node_info(v),
                                }
                            )
            if tier_entries:
                tiers[depth] = tier_entries
            frontier = nxt
            if not frontier:
                break

        return {
            "found": True,
            "target": self._node_info(target),
            "impacted_count": len(visited) - 1,
            "tiers": tiers,
        }

    def shortest_call_path(self, source: str, target: str) -> dict[str, Any]:
        """Unweighted shortest path between two symbols (Section III-G1)."""
        src_node = self.resolve_symbol(source)
        dst_node = self.resolve_symbol(target)
        if not src_node or not dst_node:
            return {
                "found": False,
                "error": f"Could not resolve {'source' if not src_node else 'target'} symbol.",
                "path": [],
            }

        # Prefer CALLS/INHERITS subgraph first
        call_edges = [
            (u, v) for u, v, d in self.graph.edges(data=True) if d.get("type") in {"CALLS", "INHERITS"}
        ]
        sub = self.graph.edge_subgraph(call_edges)
        path_nodes: Optional[list[str]] = None
        if src_node in sub and dst_node in sub:
            try:
                path_nodes = nx.shortest_path(sub, src_node, dst_node)
            except nx.NetworkXNoPath:
                path_nodes = None

        if path_nodes is None:
            try:
                path_nodes = nx.shortest_path(self.graph, src_node, dst_node)
            except nx.NetworkXNoPath:
                return {
                    "found": False,
                    "source": self._node_info(src_node),
                    "target": self._node_info(dst_node),
                    "path": [],
                    "error": "No directed path exists between these symbols.",
                }

        edges = []
        for u, v in zip(path_nodes[:-1], path_nodes[1:]):
            edata = self.graph.get_edge_data(u, v) or {}
            edges.append({"from": u, "to": v, "type": edata.get("type", "EDGE"), "line": edata.get("line")})

        return {
            "found": True,
            "source": self._node_info(src_node),
            "target": self._node_info(dst_node),
            "hops": len(path_nodes) - 1,
            "path": [self._node_info(n) for n in path_nodes],
            "edges": edges,
        }

    def stats(self) -> dict[str, Any]:
        edge_counts: dict[str, int] = defaultdict(int)
        for _, _, d in self.graph.edges(data=True):
            edge_counts[d.get("type", "OTHER")] += 1
        node_counts: dict[str, int] = defaultdict(int)
        for _, d in self.graph.nodes(data=True):
            node_counts[d.get("kind", "other")] += 1
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "edge_types": dict(edge_counts),
            "node_types": dict(node_counts),
        }

    def to_payload(self, max_nodes: int = 350) -> dict[str, Any]:
        """Serialize graph nodes and edges for the UI Canvas explorer."""
        # Prioritise connected internal code symbols first, then external/file nodes
        all_nodes = list(self.graph.nodes())

        def _priority(n: str) -> tuple[int, int, int]:
            kind = self.graph.nodes[n].get("kind", "unknown")
            kind_rank = 0 if kind in {"class", "function", "method"} else (1 if kind == "external" else 2)
            deg = self.graph.in_degree(n) + self.graph.out_degree(n)
            return (kind_rank, 0 if deg > 0 else 1, -deg)

        if len(all_nodes) > max_nodes:
            all_nodes.sort(key=_priority)
            keep = set(all_nodes[:max_nodes])
        else:
            keep = set(all_nodes)

        nodes = [self._node_info(n) | {"indegree": self.symbol_indegree(n)} for n in keep]
        edges = [
            {"source": u, "target": v, "type": d.get("type", "CALLS"), "line": d.get("line")}
            for u, v, d in self.graph.edges(data=True)
            if u in keep and v in keep
        ]
        return {"nodes": nodes, "edges": edges, "stats": self.stats()}

    def save(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        data = nx.node_link_data(self.graph)
        (cache_dir / "graph.json").write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, cache_dir: Path, chunks: list[CodeChunk]) -> "CodeGraph":
        data = json.loads((cache_dir / "graph.json").read_text(encoding="utf-8"))
        cg = cls()
        cg.graph = nx.node_link_graph(data)
        cg.chunks_by_id = {c.id: c for c in chunks}
        for n, attrs in cg.graph.nodes(data=True):
            cid = attrs.get("chunk_id")
            if cid and cid in cg.chunks_by_id:
                ch = cg.chunks_by_id[cid]
                cg.chunk_by_node[n] = ch
                cg.node_by_chunk[cid] = n
            file_p = attrs.get("file", "")
            name = attrs.get("name", "")
            qname = attrs.get("qualified_name", name)
            parent = attrs.get("parent", "")
            kind = attrs.get("kind", "")
            if kind in {"class", "function", "method"} and file_p:
                cg.file_symbols[file_p][name] = n
                cg.file_symbols[file_p][qname] = n
                cg.repo_symbols[name].append(n)
                cg.repo_qualified[qname].append(n)
                if parent:
                    cg.class_methods[file_p][parent][name] = n
        return cg
