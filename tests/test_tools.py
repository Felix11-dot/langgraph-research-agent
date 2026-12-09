"""Tools and the tool-calling executor, including every error path."""

from __future__ import annotations

from research_agent.executor import execute_tool_calls
from research_agent.tools import TOOL_REGISTRY
from research_agent.tools import web_backends as ws


def test_two_tools_are_registered_with_schemas():
    assert set(TOOL_REGISTRY) == {"web_search", "search_documents"}
    for tool in TOOL_REGISTRY.values():
        assert "query" in tool.args_schema.model_json_schema()["properties"]
        assert tool.description


def test_document_retrieval_ranks_relevant_section_first():
    out = TOOL_REGISTRY["search_documents"].invoke({"query": "LangGraph checkpointer thread_id persistence"})
    assert out["results"][0]["url"] == "kb://langgraph.md#state-persistence-and-memory"


def test_simulated_web_search_returns_labelled_results():
    out = TOOL_REGISTRY["web_search"].invoke({"query": "latest developments retrieval augmented generation"})
    assert out["backend"] == "simulated"
    assert out["results"] and out["results"][0]["url"].startswith("sim://")


def test_web_search_falls_back_when_primary_backend_fails(monkeypatch, offline_settings):
    def broken(*args, **kwargs):
        raise ws.SearchBackendError("network down")

    monkeypatch.setattr(ws, "wikipedia_search", broken)
    offline_settings.web_backend = "wikipedia"
    out = TOOL_REGISTRY["web_search"].invoke({"query": "predictive maintenance"})
    assert out["backend"] == "simulated"
    assert any("wikipedia unavailable" in w for w in out["warnings"])


def test_wikipedia_backend_parses_api_response(monkeypatch):
    """The live Wikipedia code path, exercised with canned API responses."""
    responses = iter([
        {"query": {"search": [{"title": "LangChain", "snippet": "<span>LangChain</span> is a framework"}]}},
        {"query": {"pages": {"1": {"title": "LangChain", "extract": "LangChain is a software framework."}}}},
    ])
    monkeypatch.setattr(ws, "_get_json", lambda url, timeout: next(responses))
    results = ws.wikipedia_search("langchain", k=1, timeout=1)
    assert results == [{
        "title": "Wikipedia: LangChain",
        "url": "https://en.wikipedia.org/wiki/LangChain",
        "snippet": "LangChain is a software framework.",
        "score": 0,
    }]


def test_executor_handles_unknown_tool_and_bad_arguments():
    unknown, bad = execute_tool_calls([
        {"name": "does_not_exist", "args": {"query": "x"}, "id": "1"},
        {"name": "web_search", "args": {}, "id": "2"},
    ])
    assert not unknown["ok"] and "Unknown tool" in unknown["error"]
    assert not bad["ok"] and "Invalid arguments" in bad["error"]


def test_executor_retries_transient_failure(offline_settings):
    offline_settings.fault_injection = "web_search"  # first attempt fails
    (outcome,) = execute_tool_calls([{"name": "web_search", "args": {"query": "RAG"}, "id": "1"}])
    assert outcome["ok"] and outcome["attempts"] == 2
    assert "succeeded after retry" in outcome["warnings"][0]


def test_executor_reports_persistent_failure_without_raising(offline_settings):
    offline_settings.fault_injection = "web_search!"  # every attempt fails
    (outcome,) = execute_tool_calls([{"name": "web_search", "args": {"query": "RAG"}, "id": "1"}])
    assert not outcome["ok"] and "simulated outage" in outcome["error"]


def test_executor_preserves_call_order_in_parallel():
    calls = [{"name": "search_documents", "args": {"query": q}, "id": str(i)} for i, q in enumerate(["RAG", "MES", "LangGraph"])]
    assert [o["id"] for o in execute_tool_calls(calls)] == ["0", "1", "2"]
