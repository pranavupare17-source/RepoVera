"""Synthetic context header generation for syntax-aware chunks (Section III-D)."""

from __future__ import annotations

from typing import Iterable


def _clean_summary(docstring: str, max_len: int = 240) -> str:
    """Collapse a docstring into a clean single-line summary."""
    if not docstring:
        return ""
    lines = [ln.strip() for ln in docstring.strip().splitlines() if ln.strip()]
    summary = " ".join(lines)
    if len(summary) > max_len:
        summary = summary[: max_len - 3].rstrip() + "..."
    return summary


def build_context_header(
    file_path: str,
    chunk_type: str,
    name: str,
    parent: str = "",
    parameters: str = "",
    decorators: Iterable[str] = (),
    docstring: str = "",
) -> str:
    """Build the one-line synthetic context header described in Section III-D.

    Format:
      File: f | Class: C | Method: name(params) | Decorators: [...] | Summary: docstring
    """
    parts: list[str] = [f"File: {file_path}"]

    if chunk_type == "class":
        if parent:
            parts.append(f"Scope: {parent}")
        parts.append(f"Class: {name}")
    elif chunk_type == "method" or parent:
        parts.append(f"Class: {parent}")
        sig = f"{name}{parameters}" if parameters else name
        parts.append(f"Method: {sig}")
    elif chunk_type == "function":
        sig = f"{name}{parameters}" if parameters else name
        parts.append(f"Function: {sig}")
    else:
        parts.append(f"Block: {name}")

    dec_list = [d.strip() for d in decorators if d and d.strip()]
    if dec_list:
        parts.append(f"Decorators: [{', '.join(dec_list)}]")

    summary = _clean_summary(docstring)
    if summary:
        parts.append(f"Summary: {summary}")

    return " | ".join(parts)


def build_embedding_payload(header: str, docstring: str, source: str) -> str:
    """Compose the embedding payload: header, docstring, and code in order (Section III-D)."""
    segments = [header]
    doc = (docstring or "").strip()
    if doc:
        segments.append(doc)
    segments.append(source)
    return "\n".join(segments)
