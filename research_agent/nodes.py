"""Graph nodes and routing functions.

    intake ──► planner ──► researcher ──► evaluator ──► responder
       │          │             ▲              │
       │          │             └── gaps left ─┘      (bounded loop)
       │          └── follow-up already answerable from memory ──► responder
       └── invalid input / question about the conversation ───────► responder

Every node takes the full state and returns only the keys it changes. Each reasoning step
tries the LLM first (if configured) and falls back to the deterministic policy in
`heuristics.py`, recording the failure in `errors` instead of crashing.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from . import heuristics as H
from . import llm as L
from .config import settings
from .executor import execute_tool_calls
from .state import Finding, ResearchState, Source
from .text import tokenize

MAX_KNOWLEDGE = 300  # cap on remembered findings so the checkpoint stays small


def _llm_or_none() -> Any | None:
    return L.get_llm()


# =========================================================================== intake


def intake(state: ResearchState) -> dict:
    """Validate the input, reset per-turn fields, classify intent, resolve follow-ups."""
    query = (state.get("query") or "").strip()
    llm = _llm_or_none()
    update: dict = {
        # Reset per-turn fields so nothing leaks from the previous turn.
        "plan": [],
        "pending_queries": [],
        "findings": [],
        "iteration": 0,
        "errors": [],
        "answer_mode": "",
        "reused_from_memory": 0,
        "standalone_query": query,
        "reasoning_mode": "llm" if llm else "offline",
    }

    # ---- Error case: invalid input is answered politely instead of raising.
    if not query or not tokenize(query):
        return {**update, "intent": "invalid", "route": "responder",
                "errors": ["Please enter a research topic or question (the input was empty or had no words)."]}
    if len(query) > settings.max_query_chars:
        return {**update, "intent": "invalid", "route": "responder",
                "errors": [f"That input is {len(query)} characters; please keep questions under {settings.max_query_chars}."]}

    topic = state.get("topic", "")
    errors: list[str] = []
    decided = False
    if llm is not None:
        try:
            d = L.llm_intake(llm, query, topic, state.get("messages", []))
            intent = d.intent if (d.intent != "follow_up" or topic) else "new_topic"
            standalone, new_topic = d.standalone_query or query, d.topic or topic or query
            decided = True
        except Exception as exc:
            errors.append(f"LLM intake failed ({type(exc).__name__}); used offline rules instead.")
    if not decided:
        intent, standalone, new_topic = H.classify_intent(query, topic)

    route = "responder" if intent == "meta" else "planner"
    return {**update, "intent": intent, "standalone_query": standalone, "topic": new_topic, "errors": errors, "route": route}


def route_after_intake(state: ResearchState) -> str:
    return "responder" if state.get("intent") in ("invalid", "meta") else "planner"


# =========================================================================== planner


def planner(state: ResearchState) -> dict:
    """Break the query into sub-questions; decide whether memory already answers a follow-up."""
    standalone, topic, intent = state["standalone_query"], state.get("topic", ""), state.get("intent", "new_topic")
    errors = list(state.get("errors", []))

    plan: list[str] = []
    llm = _llm_or_none()
    if llm is not None:
        try:
            plan = L.llm_plan(llm, standalone, topic)
        except Exception as exc:
            errors.append(f"LLM planner failed ({type(exc).__name__}); used offline planner instead.")
    if not plan:
        plan = H.make_plan(standalone, topic, intent)

    # Conditional decision: which sub-questions are already answered by findings from
    # earlier turns? Those are reused from memory; only the rest are researched.
    knowledge = state.get("knowledge", [])
    remembered: list[Finding] = []
    to_research = list(plan)
    if knowledge:
        to_research = []
        for q in plan:
            recalled = H.relevant_memory(q, topic, knowledge)
            if recalled and not H.find_gaps([q], recalled, topic, settings.memory_threshold):
                remembered += recalled
            else:
                to_research.append(q)

    if not to_research:  # everything answerable from memory -> skip the tools entirely
        return {"plan": plan, "findings": remembered, "errors": errors, "route": "memory", "answer_mode": "memory"}
    pending = [{"sub_question": q, "query": q} for q in to_research]
    reused = len(plan) - len(to_research)
    return {"plan": plan, "findings": remembered, "pending_queries": pending, "errors": errors,
            "route": "research", "reused_from_memory": reused}


def route_after_planner(state: ResearchState) -> str:
    return "responder" if state.get("route") == "memory" else "researcher"


# =========================================================================== researcher


def researcher(state: ResearchState) -> dict:
    """Pick tools for each pending query (function calling), execute them, collect evidence."""
    iteration = state.get("iteration", 0)
    errors = list(state.get("errors", []))
    llm = _llm_or_none()

    calls: list[dict] = []
    call_meta: dict[str, dict] = {}  # tool-call id -> the sub-question it serves
    for item in state.get("pending_queries", []):
        chosen: list[dict] = []
        if llm is not None:
            try:
                chosen = L.llm_tool_calls(llm, item["query"], iteration)
            except Exception as exc:
                errors.append(f"LLM tool selection failed ({type(exc).__name__}); used default tool policy.")
        if not chosen:
            chosen = H.choose_tool_calls(item["query"], iteration)
        for c in chosen:
            c["id"] = f"t{state.get('turn', 0)}-i{iteration}-{len(calls)}"  # unique, readable ids
            calls.append(c)
            call_meta[c["id"]] = item

    outcomes = execute_tool_calls(calls)
    # In LLM mode the model judges relevance itself, so keep every hit; offline, filter lexically.
    reasoning_offline = llm is None

    findings: list[Finding] = list(state.get("findings", []))
    seen = {(f["sub_question"], f["url"]) for f in findings}
    log_entries = []
    for o in outcomes:
        item = call_meta[o["id"]]
        log_entries.append({
            "turn": state.get("turn", 0) + 1, "iteration": iteration + 1, "sub_question": item["sub_question"],
            "tool": o["name"], "args": o["args"], "ok": o["ok"], "backend": o.get("backend", ""),
            "results": len(o.get("results", [])), "attempts": o.get("attempts", 0),
            "warnings": o.get("warnings", []), "error": o.get("error", ""), "duration_ms": o.get("duration_ms", 0),
        })
        if not o["ok"]:
            errors.append(f"Tool '{o['name']}' failed for \"{o['args'].get('query', '')}\": {o.get('error')}. Continued with the remaining sources.")
            continue
        for r in o.get("results", []):
            key = (item["sub_question"], r["url"])
            text = r.get("snippet", "")
            if key in seen or not text:
                continue
            score = H.focused_coverage(item["sub_question"], state.get("topic", ""), text, r["title"])
            if score == 0 and reasoning_offline:
                continue  # off-topic hit (e.g. LangGraph "Benefits" for a predictive-maintenance question)
            seen.add(key)
            findings.append(Finding(
                sub_question=item["sub_question"], url=r["url"], title=r["title"], text=text, tool=o["name"],
                coverage=round(score, 2),
            ))

    return {"findings": findings, "errors": errors, "tool_log": log_entries, "iteration": iteration + 1, "pending_queries": []}


# =========================================================================== evaluator


def evaluator(state: ResearchState) -> dict:
    """Reflection step: is every sub-question covered? If not, plan another (bounded) pass."""
    plan, findings, topic = state.get("plan", []), state.get("findings", []), state.get("topic", "")
    iteration = state.get("iteration", 0)
    errors = list(state.get("errors", []))

    gaps: list[str] | None = None
    llm = _llm_or_none()
    if llm is not None and findings:
        try:
            gaps = L.llm_find_gaps(llm, plan, findings)
        except Exception as exc:
            errors.append(f"LLM evaluator failed ({type(exc).__name__}); used coverage heuristic.")
    if gaps is None:
        gaps = H.find_gaps(plan, findings, topic)

    if gaps and iteration < settings.max_research_iterations:
        pending = [{"sub_question": g, "query": H.refine_query(g, topic)} for g in gaps]
        return {"pending_queries": pending, "errors": errors, "route": "research_more"}
    return {"errors": errors, "route": "respond", "answer_mode": "researched"}


def route_after_evaluator(state: ResearchState) -> str:
    return "researcher" if state.get("route") == "research_more" else "responder"


# =========================================================================== responder


def _sources_footer(answer: str, sources: dict[str, Source]) -> str:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    lines = [f"- [{s['id']}] {s['title']} — {s['url']}" for s in sorted(sources.values(), key=lambda s: s["id"]) if s["id"] in cited]
    return ("\n\n**Sources**\n" + "\n".join(lines)) if lines else ""


def _meta_answer(state: ResearchState) -> str:
    """Answer questions about the conversation itself, straight from persisted state."""
    topics = state.get("topics_history", [])
    if not topics:
        return "We haven't researched anything yet in this conversation. Give me a topic to start!"
    questions = [m.content for m in state.get("messages", [])[:-1] if isinstance(m, HumanMessage)]
    sources = sorted(state.get("sources", {}).values(), key=lambda s: s["id"])
    log = state.get("tool_log", [])
    by_tool: dict[str, int] = {}
    for e in log:
        by_tool[e["tool"]] = by_tool.get(e["tool"], 0) + 1
    parts = [
        f"So far we've researched: **{', '.join(topics)}** over {state.get('turn', 0)} turn(s).",
        "**Your questions:**\n" + "\n".join(f"- {q}" for q in questions),
        f"**Tool calls made:** {len(log)} (" + ", ".join(f"{k}: {v}" for k, v in by_tool.items()) + ")",
        "**Sources cited so far:**\n" + "\n".join(f"- [{s['id']}] {s['title']} — {s['url']}" for s in sources),
    ]
    return "\n\n".join(parts)


def responder(state: ResearchState) -> dict:
    """Write the final answer with citations, then commit this turn's findings to memory."""
    intent, topic = state.get("intent"), state.get("topic", "")
    errors = list(state.get("errors", []))
    sources: dict[str, Source] = dict(state.get("sources", {}))
    findings = state.get("findings", [])
    base = {"turn": state.get("turn", 0) + 1}

    if intent == "invalid":
        answer = "⚠️ " + " ".join(errors)
        return {**base, "messages": [AIMessage(answer)], "answer_mode": "error"}
    if intent == "meta":
        return {**base, "messages": [AIMessage(_meta_answer(state))], "answer_mode": "meta"}

    def cite(f: Finding) -> int:
        """Return a stable citation number for a finding's source, assigning one if new."""
        if f["url"] not in sources:
            sources[f["url"]] = Source(id=len(sources) + 1, title=f["title"], url=f["url"], tool=f["tool"])
        return sources[f["url"]]["id"]

    plan = state.get("plan", [])
    if not findings:
        answer = f"I couldn't find any information about **{topic}** with the available tools."
    else:
        answer = ""
        llm = _llm_or_none()
        if llm is not None:
            try:
                for f in findings[:12]:
                    cite(f)  # number the sources shown to the model
                answer = L.llm_answer(llm, state["standalone_query"], plan, findings[:12], sources, state.get("messages", []))
            except Exception as exc:
                errors.append(f"LLM answer failed ({type(exc).__name__}); used extractive summary instead.")
        if not answer:
            answer = H.synthesize_answer(topic, plan, findings, cite)

    notes = []
    if state.get("answer_mode") == "memory":
        notes.append("Answered from research gathered earlier in this conversation — no new tool calls were needed.")
    elif state.get("reused_from_memory"):
        notes.append(f"Reused earlier findings for {state['reused_from_memory']} sub-question(s); researched the rest.")
    if answer.count(H.NOT_FOUND):
        notes.append(f"Evidence was thin for {answer.count(H.NOT_FOUND)} sub-question(s) after "
                     f"{state.get('iteration', 0)} research pass(es); consider a live web backend for broader coverage.")
    notes += errors
    if notes:
        answer += "\n\n" + "\n\n".join(f"> ℹ️ {n}" for n in notes)
    answer += _sources_footer(answer, sources)

    # Commit findings to long-term memory (dedupe by url+text, newest last, capped).
    knowledge = list(state.get("knowledge", []))
    known = {(k["url"], k["text"]) for k in knowledge}
    for f in findings:
        if (f["url"], f["text"]) not in known:
            known.add((f["url"], f["text"]))
            knowledge.append(f)
    topics_history = list(state.get("topics_history", []))
    if topic and topic not in topics_history:
        topics_history.append(topic)

    return {
        **base,
        "messages": [AIMessage(answer)],
        "sources": sources,
        "knowledge": knowledge[-MAX_KNOWLEDGE:],
        "topics_history": topics_history,
        "errors": errors,
        "answer_mode": state.get("answer_mode") or "researched",
    }
