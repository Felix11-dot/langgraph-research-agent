"""Optional LLM-powered reasoning.

If LLM_MODEL is set (e.g. "openai:gpt-4o-mini"), the nodes use these functions for
intent classification, planning, tool selection (native tool calling via bind_tools),
coverage evaluation and answer writing. Each function raises on failure; the nodes catch
the error, record it, and fall back to the matching function in `heuristics.py`.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Literal

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .config import settings
from .state import Finding, Source
from .tools import TOOLS

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _build_llm(model: str) -> Any:
    from langchain.chat_models import init_chat_model  # imported lazily: optional at runtime

    return init_chat_model(model, temperature=0)


_failed_models: set[str] = set()


def get_llm() -> Any | None:
    """Return the configured chat model, or None for offline mode."""
    model = settings.llm_model
    if not model or model in _failed_models:
        return None
    try:
        return _build_llm(model)
    except Exception as exc:  # missing provider package, bad model string, no API key...
        _failed_models.add(model)  # warn once, not on every node
        log.warning("LLM '%s' unavailable (%s); using offline reasoning", model, exc)
        return None


# --------------------------------------------------------------------------- schemas


class IntakeDecision(BaseModel):
    intent: Literal["new_topic", "follow_up", "meta"] = Field(
        description="new_topic: a new research subject; follow_up: continues the previous topic; "
        "meta: a question about this conversation itself (e.g. which sources were used)."
    )
    standalone_query: str = Field(description="The user's question rewritten to be fully self-contained.")
    topic: str = Field(description="Short noun phrase naming the research topic (2-5 words).")


class ResearchPlan(BaseModel):
    sub_questions: list[str] = Field(description="1-3 focused sub-questions that together answer the query.")


class CoverageCheck(BaseModel):
    unanswered: list[str] = Field(description="Sub-questions the evidence does NOT adequately answer (empty if all answered).")


# --------------------------------------------------------------------------- calls


def _history(messages: list[AnyMessage], n: int = 6) -> str:
    return "\n".join(f"{m.type}: {str(m.content)[:400]}" for m in messages[-n:])


def llm_intake(llm: Any, query: str, topic: str, messages: list[AnyMessage]) -> IntakeDecision:
    prompt = (
        f"Current research topic: {topic or '(none yet)'}\n"
        f"Recent conversation:\n{_history(messages[:-1]) or '(none)'}\n\n"
        f"New user message: {query}\n\n"
        "Classify the message and rewrite it as a standalone research question."
    )
    return llm.with_structured_output(IntakeDecision).invoke(
        [SystemMessage("You route messages for a research assistant."), HumanMessage(prompt)]
    )


def llm_plan(llm: Any, standalone: str, topic: str) -> list[str]:
    plan: ResearchPlan = llm.with_structured_output(ResearchPlan).invoke(
        [
            SystemMessage(
                "You are a research planner. Break the question into at most "
                f"{settings.max_sub_questions} specific, non-overlapping sub-questions. "
                "Use fewer for simple questions."
            ),
            HumanMessage(f"Topic: {topic}\nQuestion: {standalone}"),
        ]
    )
    subs = [s.strip() for s in plan.sub_questions if s.strip()]
    if not subs:
        raise ValueError("planner returned no sub-questions")
    return subs[: settings.max_sub_questions]


def llm_tool_calls(llm: Any, sub_question: str, iteration: int) -> list[dict]:
    """Native function calling: the model picks tools + arguments for one sub-question."""
    hint = " The previous pass left this unanswered, so try different wording and the web." if iteration else ""
    response = llm.bind_tools(TOOLS).invoke(
        [
            SystemMessage(
                "You gather evidence for a research assistant. Call one or both tools: "
                "search_documents (internal library) and web_search (web). Always call at least one tool." + hint
            ),
            HumanMessage(sub_question),
        ]
    )
    calls = [{"name": c["name"], "args": c["args"], "id": c.get("id") or f"llm_{i}"} for i, c in enumerate(response.tool_calls)]
    if not calls:
        raise ValueError("model returned no tool calls")
    return calls


def llm_find_gaps(llm: Any, plan: list[str], findings: list[Finding]) -> list[str]:
    evidence = "\n".join(f"- ({f['sub_question']}) {f['text'][:300]}" for f in findings[:20])
    check: CoverageCheck = llm.with_structured_output(CoverageCheck).invoke(
        [
            SystemMessage("You judge whether gathered evidence answers each sub-question. Be strict but fair."),
            HumanMessage("Sub-questions:\n" + "\n".join(f"- {q}" for q in plan) + f"\n\nEvidence:\n{evidence}"),
        ]
    )
    return [q for q in check.unanswered if q in plan]


def llm_answer(
    llm: Any, standalone: str, plan: list[str], findings: list[Finding], sources: dict[str, Source], messages: list[AnyMessage]
) -> str:
    seen, context = set(), []
    for f in findings:
        if f["url"] in seen:
            continue
        seen.add(f["url"])
        context.append(f"[{sources[f['url']]['id']}] {f['title']}: {f['text'][:800]}")
    response = llm.invoke(
        [
            SystemMessage(
                "You are a careful research assistant. Answer ONLY from the numbered sources provided. "
                "Cite every factual claim with its source number in square brackets, e.g. [2]. "
                "If the sources do not cover something, say so. Use short paragraphs or bullets. "
                "Do not include a sources list; it is appended automatically."
            ),
            HumanMessage(
                f"Conversation so far:\n{_history(messages[:-1]) or '(none)'}\n\n"
                f"Question: {standalone}\nSub-questions to cover: {'; '.join(plan)}\n\n"
                "Sources:\n" + "\n".join(context)
            ),
        ]
    )
    # Some providers return a list of content blocks; `.text` flattens them to a string.
    text = getattr(response, "text", None)
    if not isinstance(text, str):  # older langchain-core: .text is a method
        text = text() if callable(text) else str(response.content)
    if not text.strip():
        raise ValueError("model returned an empty answer")
    return text.strip()
