"""Citation extraction and interval-overlap auditing (Section III-K, Eq. 8-9, Fig. 7)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from repovera.chunker import CodeChunk

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_./\\-]+):(\d+)(?:-(\d+))?\]")


def norm_path(path: str) -> str:
    """Normalise file paths for Eq. 8 comparison."""
    p = (path or "").strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


@dataclass
class CitationCheck:
    raw: str
    file: str
    start_line: int
    end_line: int
    verified: bool
    matched_chunk_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "file": self.file,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "verified": self.verified,
            "matched_chunk_id": self.matched_chunk_id,
        }


@dataclass
class AuditReport:
    total: int
    verified: int
    hallucinated: int
    faithfulness_pct: float
    all_verified: bool
    details: list[CitationCheck] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "verified": self.verified,
            "hallucinated": self.hallucinated,
            "faithfulness_pct": round(self.faithfulness_pct, 2),
            "all_verified": self.all_verified,
            "details": [d.to_dict() for d in self.details],
        }


def extract_citations(text: str) -> list[tuple[str, str, int, int]]:
    """Extract all [file:start-end] or [file:line] citations from text."""
    found: list[tuple[str, str, int, int]] = []
    for m in _CITATION_RE.finditer(text or ""):
        raw = m.group(0)
        f = m.group(1)
        s = int(m.group(2))
        e = int(m.group(3)) if m.group(3) is not None else s
        if e < s:
            s, e = e, s
        found.append((raw, f, s, e))
    return found


def audit_citations(answer: str, retrieved_chunks: list[CodeChunk]) -> AuditReport:
    """Verify every extracted citation against retrieved chunks via Eq. 8-9."""
    citations = extract_citations(answer)
    if not citations:
        return AuditReport(
            total=0,
            verified=0,
            hallucinated=0,
            faithfulness_pct=100.0,
            all_verified=True,
            details=[],
        )

    normed_chunks = [
        (norm_path(c.file), c.start_line, c.end_line, c.id) for c in retrieved_chunks
    ]

    details: list[CitationCheck] = []
    verified_count = 0
    for raw, fc, sc, ec in citations:
        nfc = norm_path(fc)
        matched_id = None
        for nfr, sr, er, cid in normed_chunks:
            # Eq. 8: norm(f_c) = norm(f_r) AND NOT(e_c < s_r OR s_c > e_r)
            if nfc == nfr and not (ec < sr or sc > er):
                matched_id = cid
                break
        is_ok = matched_id is not None
        if is_ok:
            verified_count += 1
        details.append(
            CitationCheck(
                raw=raw,
                file=nfc,
                start_line=sc,
                end_line=ec,
                verified=is_ok,
                matched_chunk_id=matched_id,
            )
        )

    total = len(citations)
    hallucinated = total - verified_count
    faithfulness = (verified_count / total) * 100.0 if total else 100.0
    return AuditReport(
        total=total,
        verified=verified_count,
        hallucinated=hallucinated,
        faithfulness_pct=faithfulness,
        all_verified=(hallucinated == 0),
        details=details,
    )
