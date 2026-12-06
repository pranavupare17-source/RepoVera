"""ReAct agent with explicit while loop over 6 tools: deterministic & Gemini engines (Section III-I)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from dotenv import load_dotenv

from repovera.chunker import CodeChunk
from repovera.tools import RepoToolbox

load_dotenv()

DEFAULT_MAX_STEPS = 6


@dataclass
class AgentStep:
    step: int
    thought: str
    action: str
    action_input: dict[str, Any]
    observation: str
    citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
            "citations": self.citations,
        }


@dataclass
class AgentResult:
    answer: str
    steps: list[AgentStep]
    observed_chunks: list[CodeChunk]
    engine: str
    budget_exhausted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "steps": [s.to_dict() for s in self.steps],
            "engine": self.engine,
            "budget_exhausted": self.budget_exhausted,
        }


def _dedup_chunks(chunks: list[CodeChunk]) -> list[CodeChunk]:
    seen: set[str] = set()
    out: list[CodeChunk] = []
    for c in chunks:
        if c.id not in seen:
            seen.add(c.id)
            out.append(c)
    return out


def _find_mentioned_symbols(query: str, toolbox: RepoToolbox) -> list[str]:
    """Match query tokens against known qualified and simple symbol names."""
    q = query or ""
    q_low = q.lower()
    matches: list[str] = []

    # Check dotted symbols first (e.g. TokenService.verify_token)
    for qname in sorted(toolbox.code_graph.repo_qualified.keys(), key=len, reverse=True):
        if len(qname) >= 3 and re.search(r"(?<![A-Za-z0-9_])" + re.escape(qname) + r"(?![A-Za-z0-9_])", q, re.IGNORECASE):
            if qname not in matches:
                matches.append(qname)

    # Check simple symbol names
    for sname in sorted(toolbox.code_graph.repo_symbols.keys(), key=len, reverse=True):
        if len(sname) >= 3 and re.search(r"(?<![A-Za-z0-9_])" + re.escape(sname) + r"(?![A-Za-z0-9_])", q, re.IGNORECASE):
            if not any(m.lower().endswith("." + sname.lower()) or m.lower() == sname.lower() for m in matches):
                matches.append(sname)
    return matches


def _compose_fallback_answer(query: str, steps: list[AgentStep]) -> str:
    """Assemble a grounded answer directly from tool observations (Fig. 5 fallback)."""
    if not steps:
        return "No tool observations were gathered for this query."
    lines = [f"Grounded findings for \"{query}\":"]
    for st in steps:
        obs_first = st.observation.strip().splitlines()[0] if st.observation.strip() else ""
        cites = " ".join(st.citations[:3])
        if cites and cites not in obs_first:
            lines.append(f"- ({st.action}) {obs_first} {cites}")
        else:
            lines.append(f"- ({st.action}) {obs_first}")
    return "\n".join(lines)


def _run_deterministic_react(
    query: str,
    toolbox: RepoToolbox,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> AgentResult:
    """Deterministic ReAct while loop using symbol matching + real tool registry."""
    q_low = (query or "").lower()
    mentioned = _find_mentioned_symbols(query, toolbox)
    executed: set[tuple[str, str]] = set()
    steps: list[AgentStep] = []
    observed_chunks: list[CodeChunk] = []

    # Check for explicitly referenced filenames
    q_tokens_low = set(re.findall(r"[a-z0-9_./\\-]+", q_low))
    matched_files = sorted({
        c.file for c in toolbox.chunks
        if c.file.lower() in q_tokens_low or c.file.lower().rsplit("/", 1)[-1] in q_tokens_low
    })

    # Build an explicit action plan queue driven by query structure and tool observations
    plan: list[tuple[str, str, dict[str, Any]]] = []
    want_callers = any(w in q_low for w in ("caller", "who calls", "trace", "upstream", "used by", "invokes it"))
    want_callees = any(w in q_low for w in ("callee", "calls what", "invokes", "downstream", "does it call"))
    want_blast = any(w in q_low for w in ("blast radius", "impact", "modified", "breaks", "changes"))
    want_path = any(w in q_low for w in ("path", "reach", "chain", "route between"))

    if want_path and len(mentioned) >= 2:
        plan.append((
            f"Find the shortest call path between {mentioned[0]} and {mentioned[1]}.",
            "find_call_path",
            {"source": mentioned[0], "target": mentioned[1]},
        ))

    if mentioned:
        primary = mentioned[0]
        plan.append((
            f"Inspect the definition and docstring of '{primary}' in the AST.",
            "view_symbol",
            {"symbol": primary},
        ))
        if want_blast:
            plan.append((
                f"Compute the transitive upstream blast radius if '{primary}' changes.",
                "get_blast_radius",
                {"symbol": primary, "max_depth": 5},
            ))
        if want_callers or "investigate" in q_low:
            plan.append((
                f"Trace incoming CALLS edges to find upstream callers of '{primary}'.",
                "get_callers",
                {"symbol": primary},
            ))
        if want_callees or "investigate" in q_low:
            plan.append((
                f"Inspect outgoing CALLS edges invoked by '{primary}'.",
                "get_callees",
                {"symbol": primary},
            ))
    elif matched_files:
        target_file = matched_files[0]
        file_syms = [c.qualified_name for c in toolbox.chunks if c.file == target_file and c.type != "block"]
        for sym in file_syms[:2]:
            plan.append((
                f"Inspect symbol '{sym}' inside referenced file '{target_file}'.",
                "view_symbol",
                {"symbol": sym},
            ))
        if not file_syms:
            plan.append((
                f"Search chunks related to referenced file '{target_file}'.",
                "code_search",
                {"query": query, "k": 5},
            ))
    else:
        plan.append((
            "No exact symbol matched in query; search the FAISS dense index with symbol boost.",
            "code_search",
            {"query": query, "k": 5},
        ))

    step_num = 0
    budget_exhausted = False
    while step_num < max_steps:
        if not plan:
            break
        thought, action, action_input = plan.pop(0)
        sig = (action, json.dumps(action_input, sort_keys=True))
        if sig in executed:
            continue
        executed.add(sig)

        step_num += 1
        fn = toolbox.registry[action]
        result = fn(**action_input)
        observed_chunks.extend(result.get("chunks", []))

        step_rec = AgentStep(
            step=step_num,
            thought=thought,
            action=action,
            action_input=action_input,
            observation=result.get("summary", ""),
            citations=result.get("citations", []),
        )
        steps.append(step_rec)

        # Reactive follow-up from tool observation (e.g., code_search discovered a symbol)
        if action == "code_search" and result.get("results"):
            top_sym = result["results"][0]["symbol"]
            if top_sym:
                plan.append((
                    f"Inspect top search candidate '{top_sym}' for exact source and docstring.",
                    "view_symbol",
                    {"symbol": top_sym},
                ))
                if want_blast:
                    plan.append((
                        f"Compute blast radius for '{top_sym}'.",
                        "get_blast_radius",
                        {"symbol": top_sym, "max_depth": 5},
                    ))
                elif want_callers or "trace" in q_low or "investigate" in q_low:
                    plan.append((
                        f"Trace callers of '{top_sym}'.",
                        "get_callers",
                        {"symbol": top_sym},
                    ))
        elif action == "get_callers" and result.get("callers") and ("trace" in q_low or "investigate" in q_low):
            first_caller = result["callers"][0]["qualified_name"]
            if step_num < max_steps and first_caller:
                plan.append((
                    f"Inspect upstream caller '{first_caller}' to understand how it invokes the target.",
                    "view_symbol",
                    {"symbol": first_caller},
                ))
    else:
        if plan:
            budget_exhausted = True

    answer = _compose_fallback_answer(query, steps)
    return AgentResult(
        answer=answer,
        steps=steps,
        observed_chunks=_dedup_chunks(observed_chunks),
        engine="deterministic",
        budget_exhausted=budget_exhausted,
    )


def _run_gemini_react(
    query: str,
    toolbox: RepoToolbox,
    api_key: str,
    model_name: str,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> AgentResult:
    """LLM-driven ReAct while loop using Gemini."""
    from google import genai

    client = genai.Client(api_key=api_key)
    tool_desc = "\n".join(
        f"- {t['name']} ({t['layer']}): {t['description']}" for t in toolbox.list_tool_specs()
    )
    system_prompt = (
        "You are RepoVera, a code investigation agent. You have 6 read-only tools:\n"
        f"{tool_desc}\n\n"
        "Respond strictly with JSON:\n"
        '{"thought": "...", "action": "tool_name_or_FINISH", "action_input": {...}, "final_answer": "..."}\n'
        "Rules: 1) Call tools until you have enough evidence, then set action='FINISH' and write final_answer. "
        "2) Cite every claim in final_answer using exact [file:start-end] citations from tool observations."
    )

    history: list[dict[str, Any]] = []
    steps: list[AgentStep] = []
    observed_chunks: list[CodeChunk] = []
    step_num = 0
    final_answer: Optional[str] = None
    budget_exhausted = False

    while step_num < max_steps:
        step_num += 1
        prompt = (
            f"{system_prompt}\n\nUser Goal: {query}\n"
            f"History so far:\n{json.dumps(history, indent=2)}\n\nNext JSON step:"
        )
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            raw = (resp.text or "").strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            payload = json.loads(m.group(0) if m else raw)
        except Exception:
            # Graceful fallback to deterministic completion if LLM call fails
            if not steps:
                return _run_deterministic_react(query, toolbox, max_steps=max_steps)
            break

        thought = str(payload.get("thought", ""))
        action = str(payload.get("action", "FINISH")).strip()
        action_input = payload.get("action_input") or {}
        if not isinstance(action_input, dict):
            action_input = {}

        if action.upper() == "FINISH" or action not in toolbox.registry:
            cand = str(payload.get("final_answer", "")).strip()
            if cand:
                final_answer = cand
                break
            if action not in toolbox.registry and not steps:
                return _run_deterministic_react(query, toolbox, max_steps=max_steps)
            break

        try:
            result = toolbox.registry[action](**action_input)
        except TypeError as exc:
            result = {"ok": False, "summary": f"Invalid arguments for {action}: {exc}", "citations": [], "chunks": []}

        observed_chunks.extend(result.get("chunks", []))
        obs_summary = result.get("summary", "")
        cites = result.get("citations", [])

        steps.append(
            AgentStep(
                step=step_num,
                thought=thought,
                action=action,
                action_input=action_input,
                observation=obs_summary,
                citations=cites,
            )
        )
        history.append(
            {
                "step": step_num,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": obs_summary[:1800],
            }
        )
    else:
        budget_exhausted = True

    if not final_answer:
        final_answer = _compose_fallback_answer(query, steps)

    return AgentResult(
        answer=final_answer,
        steps=steps,
        observed_chunks=_dedup_chunks(observed_chunks),
        engine="gemini",
        budget_exhausted=budget_exhausted,
    )


def run_react_agent(
    query: str,
    toolbox: RepoToolbox,
    max_steps: int = DEFAULT_MAX_STEPS,
    engine: Optional[str] = None,
) -> AgentResult:
    """Execute the ReAct agent using Gemini (if key present & requested) or deterministic engine."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    chosen = (engine or ("gemini" if api_key else "deterministic")).lower()
    if chosen == "gemini" and api_key:
        return _run_gemini_react(query, toolbox, api_key=api_key, model_name=model_name, max_steps=max_steps)
    return _run_deterministic_react(query, toolbox, max_steps=max_steps)
