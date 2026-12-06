"""Grounded synthesiser with citation audit and one-shot repair retry (Section III-K)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv

from repovera.auditor import AuditReport, audit_citations
from repovera.chunker import CodeChunk

load_dotenv()


@dataclass
class SynthesisResult:
    answer: str
    audit: AuditReport
    engine: str
    repaired: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "audit": self.audit.to_dict(),
            "engine": self.engine,
            "repaired": self.repaired,
        }


def _extractive_synthesize(
    query: str,
    chunks: list[CodeChunk],
    extra_context: str = "",
) -> str:
    """Deterministic grounded synthesiser when no LLM API key is configured."""
    if not chunks:
        if extra_context:
            return extra_context
        return f"No relevant code chunks were retrieved for \"{query}\"."

    parts: list[str] = []
    if extra_context:
        parts.append(extra_context.strip())

    top = chunks[:5]
    parts.append(f"Based on the retrieved repository context for \"{query}\":")
    for ch in top:
        desc = ch.docstring.strip().splitlines()[0] if ch.docstring.strip() else ""
        sig = f"{ch.qualified_name}{ch.parameters}" if ch.parameters else ch.qualified_name
        lang_tag = f"{ch.language} {ch.type}" if ch.language and ch.language != "text" else ch.type

        meaningful_lines: list[str] = []
        for ln in ch.source.splitlines():
            s = ln.strip()
            if not s or s in {"{", "}", "};", "end", "pass", '"""', "'''"}:
                continue
            if s.startswith(("@", "//", "#", "--", "/*")):
                continue
            # Skip pure signature line when signature is already printed
            if meaningful_lines == [] and ch.name and ch.name != "<anonymous>" and s.startswith(("def ", "class ", "func ", "fn ", "function ", "public ", "private ")):
                continue
            meaningful_lines.append(s[:120])
            if len(meaningful_lines) >= 3:
                break

        summary_pieces: list[str] = []
        if desc:
            summary_pieces.append(desc)
        if meaningful_lines:
            summary_pieces.append(" | ".join(f"`{ln}`" for ln in meaningful_lines))
        detail = (" — " + " — ".join(summary_pieces)) if summary_pieces else ""
        parts.append(f"- `{sig}` ({lang_tag} in `{ch.file}`){detail} {ch.citation}")

    return "\n".join(parts)


def _format_chunks_for_prompt(chunks: list[CodeChunk], max_chunks: int = 8) -> str:
    blocks = []
    for ch in chunks[:max_chunks]:
        blocks.append(
            f"--- CHUNK {ch.citation} ---\n"
            f"{ch.header}\n"
            f"{ch.source[:2000]}"
        )
    return "\n\n".join(blocks)


def _gemini_synthesize(
    query: str,
    chunks: list[CodeChunk],
    api_key: str,
    model_name: str,
    extra_context: str = "",
) -> tuple[str, AuditReport, bool]:
    from google import genai

    client = genai.Client(api_key=api_key)
    context_str = _format_chunks_for_prompt(chunks)
    valid_cites = ", ".join(c.citation for c in chunks[:10])
    extra_block = f"\nAdditional structural findings:\n{extra_context}\n" if extra_context else ""

    prompt = (
        "You are RepoVera, a precise codebase question-answering assistant.\n"
        "Answer the user's question concisely using ONLY the retrieved code chunks below.\n"
        "CRITICAL RULE: Cite EVERY factual claim inline using the exact format [file:start-end] "
        "matching the chunk citations provided below. Never invent file paths or line numbers.\n"
        f"Valid citations: {valid_cites}\n"
        f"{extra_block}\n"
        f"Retrieved Chunks:\n{context_str}\n\n"
        f"Question: {query}\nAnswer:"
    )

    resp = client.models.generate_content(model=model_name, contents=prompt)
    answer = (resp.text or "").strip()
    if not answer:
        answer = _extractive_synthesize(query, chunks, extra_context=extra_context)

    report = audit_citations(answer, chunks)
    repaired = False

    # One repair retry if any citation failed Eq. 8 verification
    if report.hallucinated > 0:
        bad = [d.raw for d in report.details if not d.verified]
        repair_prompt = (
            "Your previous answer contained citations that do NOT overlap any retrieved chunk: "
            f"{', '.join(bad)}.\n"
            f"Valid chunk citations you are allowed to cite: {valid_cites}.\n"
            "Rewrite the answer accurately using ONLY citations from the retrieved chunks above "
            "in [file:start-end] format.\n\n"
            f"Previous answer:\n{answer}\n\nRepaired answer:"
        )
        try:
            resp2 = client.models.generate_content(model=model_name, contents=repair_prompt)
            repaired_ans = (resp2.text or "").strip()
            if repaired_ans:
                answer = repaired_ans
                report = audit_citations(answer, chunks)
                repaired = True
        except Exception:
            pass

    return answer, report, repaired


def synthesize_answer(
    query: str,
    chunks: list[CodeChunk],
    extra_context: str = "",
    use_llm: Optional[bool] = None,
) -> SynthesisResult:
    """Produce a grounded answer and audit every [file:start-end] citation."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    should_use_llm = bool(api_key) if use_llm is None else (use_llm and bool(api_key))
    if should_use_llm and chunks:
        try:
            answer, report, repaired = _gemini_synthesize(
                query, chunks, api_key=api_key, model_name=model_name, extra_context=extra_context
            )
            return SynthesisResult(answer=answer, audit=report, engine="gemini", repaired=repaired)
        except Exception:
            pass

    answer = _extractive_synthesize(query, chunks, extra_context=extra_context)
    report = audit_citations(answer, chunks)
    return SynthesisResult(answer=answer, audit=report, engine="extractive", repaired=False)
