"""The graph's shared state.

LangGraph passes one `ResearchState` dict through every node; each node returns a partial
update that is merged in. Because the graph is compiled with a checkpointer, this whole
dict is saved after every step and restored on the next turn of the same thread_id —
that is what gives the agent memory across turns (and across process restarts).

Field lifetimes:
  * per-turn fields   (query, plan, findings, iteration, errors...) are reset by `intake`
  * session fields    (messages, topic, knowledge, sources, tool_log, turn) accumulate
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Intent = Literal["new_topic", "follow_up", "meta", "invalid"]


class Source(TypedDict):
    id: int  # stable citation number within the conversation, e.g. [3]
    title: str
    url: str
    tool: str  # which tool produced it


class Finding(TypedDict):
    sub_question: str
    url: str
    title: str
    text: str
    tool: str
    coverage: float  # fraction of the sub-question's content words present (0..1)


class ResearchState(TypedDict, total=False):
    # ---- conversation (session) ----
    # add_messages is a reducer: new messages are appended, not overwritten.
    messages: Annotated[list[AnyMessage], add_messages]
    turn: int
    topic: str  # current research topic, used to resolve follow-ups ("its", "they"...)
    topics_history: list[str]
    knowledge: list[Finding]  # every finding from every turn = the agent's research memory
    sources: dict[str, Source]  # url -> Source; numbering is stable across turns
    # operator.add reducer: each node appends its tool calls to a session-wide audit log.
    tool_log: Annotated[list[dict], operator.add]

    # ---- current turn ----
    query: str  # raw user input for this turn
    intent: Intent
    standalone_query: str  # follow-up rewritten to be self-contained
    plan: list[str]  # sub-questions produced by the planner
    pending_queries: list[str]  # queries the researcher should run next
    findings: list[Finding]  # evidence gathered this turn
    iteration: int  # research passes done this turn (bounded by max_research_iterations)
    route: str  # last routing decision (for observability)
    answer_mode: str  # researched | memory | meta | error
    reused_from_memory: int  # sub-questions answered from earlier turns' findings
    errors: list[str]  # non-fatal problems surfaced to the user
    reasoning_mode: str  # "llm" or "offline"
