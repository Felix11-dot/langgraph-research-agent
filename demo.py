"""Scripted demo for recording a video (or a live walkthrough).

    python demo.py            # run straight through
    python demo.py --pause    # wait for Enter between steps (good for screen recording)

It shows, in order:
  1. a multi-step query (planner -> several tool calls -> evaluator -> cited answer)
  2. state across turns: a pronoun follow-up ("its") resolved from the saved topic
  3. a follow-up answered purely from memory (no tool calls)
  4. "What about CrewAI?" -> comparison plan that reuses earlier findings
  5. a simulated restart: brand-new process objects, same SQLite file + thread_id
  6. graceful error handling: a web-search outage and an empty input
"""

from __future__ import annotations

import argparse
import os
import uuid

from rich.rule import Rule

from main import console, run_turn, show_state
from research_agent.config import settings
from research_agent.graph import ResearchAgent, sqlite_checkpointer


def step(title: str, pause: bool) -> None:
    console.print()
    console.print(Rule(f"[bold magenta]{title}"))
    if pause:
        console.input("[dim](press Enter)[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause", action="store_true", help="wait for Enter between steps")
    args = parser.parse_args()

    db = "demo_checkpoints.sqlite"
    if os.path.exists(db):
        os.remove(db)
    thread = f"demo-{uuid.uuid4().hex[:4]}"
    console.print(f"[bold]Demo thread:[/bold] {thread}   [bold]checkpoints:[/bold] {db}   "
                  f"[bold]reasoning:[/bold] {settings.llm_model or 'offline'}   [bold]web:[/bold] {settings.web_backend}")

    agent = ResearchAgent(thread, sqlite_checkpointer(db))

    step("1 · Multi-step research query", args.pause)
    run_turn(agent, "Research LangGraph and how it manages state for AI agents")

    step("2 · Follow-up using a pronoun — resolved from saved state", args.pause)
    run_turn(agent, "What are its main limitations?")

    step("3 · Follow-up answered from memory — no tool calls", args.pause)
    run_turn(agent, "How does it persist state?")

    step("4 · Topic shift that builds on earlier research", args.pause)
    run_turn(agent, "What about CrewAI?")

    step("5 · Simulated restart: new agent + new DB connection, same thread_id", args.pause)
    del agent
    agent = ResearchAgent(thread, sqlite_checkpointer(db))
    show_state(agent)
    run_turn(agent, "What sources did you use?")

    step("6a · Error handling: web search outage (injected) — agent degrades gracefully", args.pause)
    settings.fault_injection = "web_search!"
    run_turn(agent, "What are the latest developments in retrieval-augmented generation?")
    settings.fault_injection = ""

    step("6b · Error handling: empty input", args.pause)
    run_turn(agent, "   ")

    console.print(Rule("[bold green]Demo complete"))
    console.print(f"Resume this conversation any time:  [cyan]python main.py --db {db} --thread {thread}[/cyan]")


if __name__ == "__main__":
    main()
