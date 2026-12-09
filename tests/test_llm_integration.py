"""Integration test of the real LLM code path against a local OpenAI-compatible mock server.

A genuine `ChatOpenAI` model (via `init_chat_model`) talks HTTP to a tiny in-process server
that returns well-formed chat-completion payloads: structured outputs, native tool calls and
a cited answer. This proves the request/response plumbing (bind_tools, with_structured_output,
tool_calls parsing) works end-to-end without network access or an API key.
Skipped automatically if langchain-openai is not installed.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("langchain_openai")

from research_agent import llm as L  # noqa: E402
from research_agent.graph import ResearchAgent  # noqa: E402

STRUCTURED = {
    "IntakeDecision": {"intent": "new_topic", "standalone_query": "What is a manufacturing execution system?", "topic": "MES"},
    "ResearchPlan": {"sub_questions": ["What is a manufacturing execution system?", "How does MES differ from ERP?"]},
    "CoverageCheck": {"unanswered": []},
}


class MockOpenAI(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def log_message(self, *args):  # keep test output quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockOpenAI.requests.append(body)
        message: dict = {"role": "assistant", "content": None}

        fmt = body.get("response_format") or {}
        tools = body.get("tools") or []
        tool_names = [t["function"]["name"] for t in tools]
        if fmt.get("type") == "json_schema":  # with_structured_output (json_schema method)
            message["content"] = json.dumps(STRUCTURED[fmt["json_schema"]["name"]])
        elif len(tool_names) == 1 and tool_names[0] in STRUCTURED:  # with_structured_output (function method)
            message["tool_calls"] = [_tool_call(tool_names[0], STRUCTURED[tool_names[0]])]
        elif tools:  # bind_tools: the model decides to call both research tools
            question = body["messages"][-1]["content"]
            message["tool_calls"] = [
                _tool_call("search_documents", {"query": question}, "call_a"),
                _tool_call("web_search", {"query": question}, "call_b"),
            ]
        else:  # final answer
            message["content"] = "An MES tracks production on the shop floor in real time [1]."

        payload = {
            "id": "chatcmpl-mock", "object": "chat.completion", "created": 0, "model": body.get("model", "mock"),
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _tool_call(name: str, args: dict, call_id: str = "call_s") -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def mock_openai(monkeypatch, offline_settings):
    server = HTTPServer(("127.0.0.1", 0), MockOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    offline_settings.llm_model = "openai:gpt-4o-mini"
    L._build_llm.cache_clear()
    MockOpenAI.requests = []
    yield MockOpenAI.requests
    server.shutdown()
    L._build_llm.cache_clear()


def test_full_turn_with_real_chat_model_class(mock_openai):
    agent = ResearchAgent()
    visited = [node for node, _ in agent.stream("Explain MES")]
    state = agent.state()
    answer = state["messages"][-1].content

    assert state["reasoning_mode"] == "llm" and not state["errors"], state["errors"]
    assert visited == ["intake", "planner", "researcher", "evaluator", "responder"]
    assert state["topic"] == "MES"
    assert state["plan"] == STRUCTURED["ResearchPlan"]["sub_questions"]
    # The model's native tool calls were executed: 2 sub-questions x 2 tools.
    assert sorted(e["tool"] for e in state["tool_log"]) == ["search_documents"] * 2 + ["web_search"] * 2
    assert answer.startswith("An MES tracks production") and "- [1]" in answer
    # The tool schemas were really sent to the model.
    sent_tools = {t["function"]["name"] for r in mock_openai if r.get("tools") for t in r["tools"]}
    assert {"search_documents", "web_search"} <= sent_tools
