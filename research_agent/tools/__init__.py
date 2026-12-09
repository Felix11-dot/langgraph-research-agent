"""Tool definitions exposed to the agent.

Tools are declared with LangChain's `@tool` decorator, which gives each one a name,
a description and a JSON schema for its arguments. The same objects are:
  * bound to the LLM with `llm.bind_tools(TOOLS)` in LLM mode (native function calling), and
  * looked up by name in `TOOL_REGISTRY` by our executor, which actually runs them.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from ..config import settings
from .knowledge_base import search_knowledge_base
from .web_backends import run_web_search


@tool
def web_search(query: str) -> dict:
    """Search the web for up-to-date or general information on a topic.

    Use for recent developments, news, trends, comparisons, or anything the internal
    knowledge base is unlikely to cover. Returns titles, URLs and text snippets.
    """
    return run_web_search(
        query,
        preferred=settings.web_backend,
        tavily_key=settings.tavily_api_key,
        corpus_path=settings.web_corpus_path,
        k=settings.results_per_tool,
        timeout=settings.tool_timeout_s,
    )


@tool("search_documents")
def search_documents(query: str) -> dict:
    """Retrieve passages from the curated internal document library.

    Covers AI agents, LangGraph, tool calling, RAG, vector databases, multi-agent
    systems and manufacturing software (ERP, MES, WMS). Prefer this for definitions,
    explanations, benefits and limitations of these topics.
    """
    return {
        "backend": "knowledge_base",
        "results": search_knowledge_base(query, settings.knowledge_base_dir, k=settings.results_per_tool),
        "warnings": [],
    }


TOOLS: list[BaseTool] = [web_search, search_documents]
TOOL_REGISTRY: dict[str, BaseTool] = {t.name: t for t in TOOLS}

__all__ = ["TOOLS", "TOOL_REGISTRY", "web_search", "search_documents"]
