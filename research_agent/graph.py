"""Graph assembly, persistence, and a small convenience wrapper (`ResearchAgent`)."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .config import settings
from .nodes import (
    evaluator,
    intake,
    planner,
    researcher,
    responder,
    route_after_evaluator,
    route_after_intake,
    route_after_planner,
)
from .state import ResearchState


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Wire the five nodes together with three conditional edges and compile."""
    g = StateGraph(ResearchState)
    g.add_node("intake", intake)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("evaluator", evaluator)
    g.add_node("responder", responder)

    g.add_edge(START, "intake")
    # 1) Invalid input or a question about the conversation skips research entirely.
    g.add_conditional_edges("intake", route_after_intake, {"planner": "planner", "responder": "responder"})
    # 2) A follow-up already covered by earlier findings is answered from memory.
    g.add_conditional_edges("planner", route_after_planner, {"researcher": "researcher", "responder": "responder"})
    g.add_edge("researcher", "evaluator")
    # 3) Reflection loop: research again while sub-questions remain unanswered (bounded).
    g.add_conditional_edges("evaluator", route_after_evaluator, {"researcher": "researcher", "responder": "responder"})
    g.add_edge("responder", END)

    return g.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: str | None = None) -> SqliteSaver:
    """Durable checkpointer: conversation state survives process restarts."""
    conn = sqlite3.connect(path or settings.checkpoint_db, check_same_thread=False)
    return SqliteSaver(conn)


class ResearchAgent:
    """Thin wrapper: one compiled graph + one conversation thread."""

    def __init__(self, thread_id: str | None = None, checkpointer: BaseCheckpointSaver | None = None):
        self.checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
        self.graph = build_graph(self.checkpointer)
        self.thread_id = thread_id or uuid.uuid4().hex[:8]

    @property
    def config(self) -> dict[str, Any]:
        # recursion_limit is a hard safety net on top of max_research_iterations.
        return {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 25}

    @staticmethod
    def _input(query: str) -> dict:
        return {"query": query, "messages": [HumanMessage(query)]}

    def ask(self, query: str) -> str:
        """Run one turn and return the answer text."""
        result = self.graph.invoke(self._input(query), self.config)
        return result["messages"][-1].content

    def stream(self, query: str) -> Iterator[tuple[str, dict]]:
        """Yield (node_name, state_update) after each node runs — used for the live trace."""
        for chunk in self.graph.stream(self._input(query), self.config, stream_mode="updates"):
            for node, update in chunk.items():
                yield node, update or {}

    def state(self) -> dict:
        return self.graph.get_state(self.config).values

    def history(self) -> list[Any]:
        return list(self.graph.get_state_history(self.config))


if __name__ == "__main__":
    # `python -m research_agent.graph` prints the compiled graph as Mermaid,
    # so the architecture diagram can always be regenerated from the real code.
    print(build_graph().get_graph().draw_mermaid())
