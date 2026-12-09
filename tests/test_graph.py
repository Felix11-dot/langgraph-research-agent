"""End-to-end graph behaviour: structure, multi-turn state, persistence, errors, LLM mode."""

from __future__ import annotations

import re

from langchain_core.messages import AIMessage

from research_agent import nodes
from research_agent.graph import ResearchAgent, build_graph, sqlite_checkpointer
from research_agent.llm import CoverageCheck, IntakeDecision, ResearchPlan


def run(agent: ResearchAgent, query: str) -> tuple[str, list[str], dict]:
    """Ask a question; return (answer, nodes visited in order, final state)."""
    visited = [node for node, _ in agent.stream(query)]
    state = agent.state()
    return state["messages"][-1].content, visited, state


# ------------------------------------------------------------------ structure


def test_graph_has_five_nodes_and_conditional_edges():
    g = build_graph().get_graph()
    assert {"intake", "planner", "researcher", "evaluator", "responder"} <= set(g.nodes)
    conditional = {(e.source, e.target) for e in g.edges if e.conditional}
    assert ("intake", "responder") in conditional  # skip research
    assert ("planner", "responder") in conditional  # answer from memory
    assert ("evaluator", "researcher") in conditional  # reflection loop


# ------------------------------------------------------------------ multi-turn


def test_multi_turn_conversation_keeps_state():
    agent = ResearchAgent()

    answer, visited, state = run(agent, "Research LangGraph and how it manages state for AI agents")
    assert visited == ["intake", "planner", "researcher", "evaluator", "responder"]
    assert state["topic"] == "LangGraph" and state["turn"] == 1
    assert re.search(r"\[\d+\]", answer) and "**Sources**" in answer  # cited answer
    calls_after_turn1 = len(state["tool_log"])
    assert calls_after_turn1 >= 2

    # Follow-up with a pronoun is resolved using the persisted topic.
    answer, _, state = run(agent, "What are its main limitations?")
    assert state["standalone_query"] == "What are LangGraph's main limitations?"
    assert "steeper learning curve" in answer

    # A follow-up fully covered by earlier findings skips the tools (planner -> responder).
    calls_before = len(state["tool_log"])
    answer, visited, state = run(agent, "How does it persist state?")
    assert visited == ["intake", "planner", "responder"]
    assert state["answer_mode"] == "memory" and len(state["tool_log"]) == calls_before
    assert "checkpointer" in answer

    # Meta question answered straight from state.
    answer, visited, state = run(agent, "What sources did you use?")
    assert visited == ["intake", "responder"]
    assert "LangGraph" in answer and "kb://langgraph.md" in answer
    assert len(state["messages"]) == 8  # 4 user + 4 assistant messages


def test_citation_numbers_are_stable_across_turns():
    agent = ResearchAgent()
    run(agent, "What is LangGraph?")
    first = dict(agent.state()["sources"])
    run(agent, "What about CrewAI?")
    later = agent.state()["sources"]
    assert all(later[url]["id"] == src["id"] for url, src in first.items())


def test_reflection_loop_runs_second_pass_with_web():
    agent = ResearchAgent()
    answer, visited, state = run(agent, "What is predictive maintenance?")
    assert visited.count("researcher") == 2 and state["iteration"] == 2
    assert any(e["tool"] == "web_search" and e["iteration"] == 2 for e in state["tool_log"])
    assert "sensor" in answer


def test_threads_are_isolated():
    checkpointer = ResearchAgent().checkpointer
    a = ResearchAgent("alice", checkpointer)
    b = ResearchAgent("bob", checkpointer)
    run(a, "What is LangGraph?")
    assert b.state() == {}


def test_answer_quality_picks_the_right_sections():
    """Regression: definitions cite the Overview; "how does X work" cites the how-it-works section."""
    answer, _, _ = run(ResearchAgent(), "What is retrieval-augmented generation?")
    sections = {block.split("\n")[0]: block for block in answer.split("\n\n")}
    first_bullet = lambda heading: sections[heading].split("\n")[1]  # noqa: E731
    assert "is a technique that improves language model answers" in first_bullet("**What is retrieval-augmented generation?**")
    assert "During indexing" in first_bullet("**How does retrieval-augmented generation work?**") or \
           "pipeline has two phases" in first_bullet("**How does retrieval-augmented generation work?**")


# ------------------------------------------------------------------ persistence


def test_state_survives_process_restart(tmp_path):
    db = str(tmp_path / "checkpoints.sqlite")
    first = ResearchAgent("persist-me", sqlite_checkpointer(db))
    run(first, "What is retrieval-augmented generation?")
    del first

    # A brand-new agent + new DB connection, as after restarting the program.
    second = ResearchAgent("persist-me", sqlite_checkpointer(db))
    state = second.state()
    assert state["turn"] == 1 and state["topic"] == "retrieval-augmented generation"
    _, _, state = run(second, "What are its limitations?")
    assert state["standalone_query"] == "What are retrieval-augmented generation's limitations?"
    assert state["turn"] == 2


# ------------------------------------------------------------------ errors


def test_empty_input_is_handled_gracefully():
    answer, visited, state = run(ResearchAgent(), "   ")
    assert visited == ["intake", "responder"]
    assert state["answer_mode"] == "error" and "Please enter a research topic" in answer


def test_overlong_input_is_rejected_politely():
    answer, _, _ = run(ResearchAgent(), "word " * 200)
    assert "please keep questions under" in answer


def test_permanent_tool_outage_still_produces_an_answer(offline_settings):
    offline_settings.fault_injection = "web_search!"
    answer, _, state = run(ResearchAgent(), "What are the latest developments in retrieval-augmented generation?")
    assert any("web_search" in e and "failed" in e for e in state["errors"])
    assert "Tool 'web_search' failed" in answer  # surfaced to the user...
    assert "kb://retrieval_augmented_generation.md" in answer  # ...but answered from documents


# ------------------------------------------------------------------ LLM mode


class FakeLLM:
    """Duck-typed stand-in for a LangChain chat model (no network)."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.tool_requests: list[str] = []

    def with_structured_output(self, schema):
        outer = self

        class Runner:
            def invoke(self, messages):
                if outer.fail:
                    raise RuntimeError("provider down")
                if schema is IntakeDecision:
                    return IntakeDecision(intent="new_topic", standalone_query="What is RAG?", topic="RAG")
                if schema is ResearchPlan:
                    return ResearchPlan(sub_questions=["What is RAG?", "What are the limitations of RAG?"])
                if schema is CoverageCheck:
                    return CoverageCheck(unanswered=[])
                raise AssertionError(schema)

        return Runner()

    def bind_tools(self, tools):
        outer = self
        assert {t.name for t in tools} == {"web_search", "search_documents"}

        class Bound:
            def invoke(self, messages):
                query = messages[-1].content
                outer.tool_requests.append(query)
                return AIMessage(content="", tool_calls=[{"name": "search_documents", "args": {"query": query}, "id": "c1"}])

        return Bound()

    def invoke(self, messages):
        if self.fail:
            raise RuntimeError("provider down")
        return AIMessage(content="RAG grounds answers in retrieved documents [1].")


def test_llm_mode_uses_native_tool_calls_and_cites_sources(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(nodes, "_llm_or_none", lambda: llm)
    answer, visited, state = run(ResearchAgent(), "Tell me about RAG")
    assert state["reasoning_mode"] == "llm" and state["plan"] == ["What is RAG?", "What are the limitations of RAG?"]
    assert llm.tool_requests == state["plan"]  # the model chose the tool calls
    assert answer.startswith("RAG grounds answers")
    assert "- [1]" in answer and "- [2]" not in answer  # only cited sources are listed


def test_llm_failures_fall_back_to_offline_reasoning(monkeypatch):
    monkeypatch.setattr(nodes, "_llm_or_none", lambda: FakeLLM(fail=True))
    answer, visited, state = run(ResearchAgent(), "What is RAG?")
    assert visited[-1] == "responder" and "**Sources**" in answer
    assert any("LLM intake failed" in e for e in state["errors"])
    assert any("LLM answer failed" in e for e in state["errors"])
