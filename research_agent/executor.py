"""The tool/function-calling mechanism.

The agent (LLM or offline policy) produces *tool calls* in the standard LangChain shape:
    {"name": "web_search", "args": {"query": "..."}, "id": "call_1"}

`execute_tool_calls` turns those requests into results, and is where all tool-level error
handling lives:
  1. Unknown tool name           -> structured error, no crash
  2. Invalid arguments           -> validated against the tool's JSON schema first
  3. Exceptions / timeouts       -> retried (settings.tool_retries), then reported as an error
  4. Independent calls           -> executed in parallel threads
Every call returns a `ToolOutcome` dict that is logged into the graph state for auditing.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, TypedDict

from pydantic import ValidationError

from .config import settings
from .tools import TOOL_REGISTRY


class ToolOutcome(TypedDict, total=False):
    id: str
    name: str
    args: dict[str, Any]
    ok: bool
    backend: str
    results: list[dict]
    warnings: list[str]
    error: str
    attempts: int
    duration_ms: int


class InjectedFault(RuntimeError):
    """Raised on purpose (FAULT_INJECTION) to demonstrate graceful error handling."""


def _should_inject_fault(name: str, attempt: int) -> bool:
    """FAULT_INJECTION="web_search" fails the first attempt; "web_search!" fails every attempt."""
    for spec in filter(None, (s.strip() for s in settings.fault_injection.split(","))):
        if spec == f"{name}!" or (spec == name and attempt == 1):
            return True
    return False


def _run_single(call: dict) -> ToolOutcome:
    name, args = call.get("name", ""), call.get("args") or {}
    outcome: ToolOutcome = {"id": call.get("id", ""), "name": name, "args": args, "ok": False, "attempts": 0}
    start = time.perf_counter()

    tool = TOOL_REGISTRY.get(name)
    if tool is None:
        outcome["error"] = f"Unknown tool '{name}'. Available: {', '.join(TOOL_REGISTRY)}"
        return outcome

    # Validate arguments against the tool's schema before running anything.
    try:
        tool.args_schema.model_validate(args)
    except ValidationError as exc:
        outcome["error"] = f"Invalid arguments for {name}: {exc.errors()[0]['msg']}"
        return outcome

    last_error = ""
    for attempt in range(1, settings.tool_retries + 2):
        outcome["attempts"] = attempt
        try:
            if _should_inject_fault(name, attempt):
                raise InjectedFault(f"simulated outage of {name} (attempt {attempt})")
            # Run in a worker so a hung network call cannot block the agent forever.
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(tool.invoke, args).result(timeout=settings.tool_timeout_s * 2)
            outcome.update(
                ok=True,
                backend=result.get("backend", name),
                results=result.get("results", []),
                warnings=result.get("warnings", []),
            )
            if attempt > 1:
                outcome["warnings"] = [f"succeeded after retry ({last_error})"] + outcome["warnings"]
            break
        except FutureTimeout:
            last_error = f"timed out after {settings.tool_timeout_s * 2:.0f}s"
        except Exception as exc:  # any tool failure is captured, never propagated
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt <= settings.tool_retries:
            time.sleep(0.2 * attempt)  # tiny backoff before retrying
    else:
        outcome["error"] = last_error

    outcome["duration_ms"] = int((time.perf_counter() - start) * 1000)
    return outcome


def execute_tool_calls(tool_calls: list[dict]) -> list[ToolOutcome]:
    """Execute tool calls (in parallel) and return outcomes in the original order."""
    if not tool_calls:
        return []
    with ThreadPoolExecutor(max_workers=min(4, len(tool_calls))) as pool:
        return list(pool.map(_run_single, tool_calls))
