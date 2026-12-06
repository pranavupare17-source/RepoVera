"""Rule-based query router (Section III-J, Fig. 6, Table IV)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

VALID_ROUTES = {
    "auto",
    "hybrid_rrf",
    "dense_faiss",
    "bm25_lexical",
    "graph_traversal",
    "react_agent",
}

_REACT_PATTERNS = [
    r"\binvestigate\b",
    r"\btrace\b",
    r"\bstep[- ]by[- ]step\b",
    r"\bwalk\s+through\b",
    r"\bfull\s+flow\b",
    r"\bend[- ]to[- ]end\b",
    r"\bdiagnose\b",
    r"\bdeep\s+dive\b",
]

_GRAPH_PATTERNS = [
    r"\bblast\s+radius\b",
    r"\bcallers?\b",
    r"\bcallees?\b",
    r"\bwho\s+calls\b",
    r"\bwhat\s+calls\b",
    r"\bcalled\s+by\b",
    r"\bcall\s+path\b",
    r"\bshortest\s+path\b",
    r"\bpath\s+(?:from|between)\b",
    r"\bimpact(?:ed)?\b",
    r"\bmodifi(?:ed|es|y)\b",
    r"\bwhat\s+breaks\b",
    r"\bif\b.+\bchang(?:e|es|ed)\b",
    r"\binherit(?:s|ance)?\b",
    r"\bsubclass(?:es)?\b",
    r"\bdependenc(?:y|ies)\s+of\b",
    r"\bsimilar\s+changes?\b",
    r"\brecommend\s+changes?\b",
    r"\bco[- ]?changes?\b",
]

_CONCEPTUAL_STARTERS = (
    "how does ",
    "why does ",
    "why is ",
    "what is the purpose",
    "explain ",
    "describe ",
    "how do ",
    "what prevents ",
    "how are ",
)

_STOPWORDS = {
    "how", "does", "the", "system", "prevent", "is", "are", "was", "were", "in", "on", "at",
    "of", "to", "for", "with", "by", "from", "and", "or", "a", "an", "what", "why", "when",
    "where", "which", "who", "whom", "this", "that", "these", "those", "it", "its", "do",
    "can", "could", "would", "should", "be", "been", "being", "have", "has", "had",
}


@dataclass
class RouteDecision:
    route: str
    reason: str
    forced: bool = False


def _has_code_identifier_syntax(query: str) -> bool:
    """Detect dotted symbols, snake_case, or camelCase/PascalCase identifiers."""
    if re.search(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*", query):
        return True
    if re.search(r"\b[a-zA-Z0-9]+_[a-zA-Z0-9_]+\b", query):
        return True
    if re.search(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b", query):
        return True
    if re.search(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b", query):
        return True
    return False


def _split_symbol_parts(sym: str) -> set[str]:
    parts: set[str] = set()
    for seg in re.split(r"[._/\\]+", sym):
        if not seg:
            continue
        parts.add(seg.lower())
        for sub in re.findall(r"[A-Z]?[a-z]+|[A-Z]+|[0-9]+", seg):
            if len(sub) >= 3:
                parts.add(sub.lower())
    return parts


def route_query(
    query: str,
    known_symbols: Optional[Iterable[str]] = None,
    forced_mode: Optional[str] = None,
) -> RouteDecision:
    """Select retrieval route using Fig. 6 top-to-bottom rules, or honour forced_mode."""
    if forced_mode and forced_mode != "auto":
        if forced_mode not in VALID_ROUTES:
            raise ValueError(f"Invalid mode {forced_mode!r}; expected one of {sorted(VALID_ROUTES)}")
        return RouteDecision(route=forced_mode, reason=f"Forced route override: {forced_mode}", forced=True)

    q = (query or "").strip()
    q_low = q.lower()

    # Rule 1: Multi-step wording -> ReAct agent
    for pat in _REACT_PATTERNS:
        m = re.search(pat, q_low)
        if m:
            return RouteDecision(
                route="react_agent",
                reason=f"Multi-step investigation wording detected ('{m.group(0)}').",
            )

    # Rule 2: Graph wording -> Graph traversal
    for pat in _GRAPH_PATTERNS:
        m = re.search(pat, q_low)
        if m:
            return RouteDecision(
                route="graph_traversal",
                reason=f"Structural dependency wording detected ('{m.group(0)}').",
            )

    # Rule 3: Known symbol or camelCase / snake_case / dotted token -> BM25 lexical
    sym_set = {s for s in (known_symbols or ()) if s and len(s) >= 2}
    q_tokens = set(re.findall(r"[A-Za-z0-9_.]+", q))
    q_tokens_low = {t.lower() for t in q_tokens}
    sym_low_map = {s.lower(): s for s in sym_set}

    matched_known = [sym_low_map[t] for t in q_tokens_low if t in sym_low_map and t not in _STOPWORDS]
    if matched_known or _has_code_identifier_syntax(q):
        detail = matched_known[0] if matched_known else "identifier syntax (camelCase/snake_case/dotted)"
        return RouteDecision(
            route="bm25_lexical",
            reason=f"Exact symbol or code identifier detected ({detail}).",
        )

    # Rule 4: Purely conceptual, no symbol named -> Dense FAISS
    # Distinguish purely conceptual ("How does the system prevent replay attacks?")
    # from hybrid technical queries naming concrete repo component terms ("How is token expiration verified in the database pool?").
    content_words = {
        w for w in re.findall(r"[a-z]{3,}", q_low) if w not in _STOPWORDS
    }
    symbol_component_vocab: set[str] = set()
    for s in sym_set:
        symbol_component_vocab.update(_split_symbol_parts(s))

    # Count distinct multi-part symbol overlaps (e.g. 'database' + 'pool' -> DatabasePool)
    paired_component_hits = 0
    for s in sym_set:
        parts = {p for p in _split_symbol_parts(s) if len(p) >= 4}
        if len(parts) >= 2 and len(parts & content_words) >= 2:
            paired_component_hits += 1

    is_conceptual = any(q_low.startswith(prefix) for prefix in _CONCEPTUAL_STARTERS) or (
        "?" in q and len(content_words & symbol_component_vocab) <= 1
    )
    if is_conceptual and paired_component_hits == 0 and len(content_words & symbol_component_vocab) <= 1:
        return RouteDecision(
            route="dense_faiss",
            reason="Purely conceptual question with no specific symbol or component cluster named.",
        )

    # Rule 5: Default -> Hybrid RRF
    return RouteDecision(
        route="hybrid_rrf",
        reason="Technical query combining conceptual intent and codebase terms; using Hybrid RRF.",
    )
