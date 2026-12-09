"""Interactive command-line interface for the Research Assistant Agent.

    python main.py                      # new conversation (persisted to checkpoints.sqlite)
    python main.py --thread demo        # resume / continue the conversation "demo"
    python main.py --thread demo -q "What is LangGraph?"   # one-shot question
    python main.py --offline            # ignore LLM_MODEL, use deterministic reasoning

Inside the chat:  /state  /sources  /tools  /history  /new  /thread <id>  /help  /quit
"""

from __future__ import annotations

import argparse
import sys
import uuid

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from research_agent.config import settings
from research_agent.graph import ResearchAgent, sqlite_checkpointer

console = Console()

HELP = """[bold]Commands[/bold]
  /state          show the persisted agent state for this thread
  /sources        list every source cited in this conversation
  /tools          show the tool-call audit log
  /history        list checkpoints saved for this thread
  /new            start a fresh conversation thread
  /thread <id>    switch to (or resume) another thread
  /help           show this help
  /quit           exit (state is already saved — resume later with --thread)"""


def describe_update(node: str, update: dict) -> str | None:
    """Turn a node's state update into a one-line trace for the live view."""
    if node == "intake":
        line = f"intent=[bold]{update.get('intent')}[/bold]  mode={update.get('reasoning_mode')}"
        if update.get("intent") == "follow_up":
            line += f"  rewritten → “{update.get('standalone_query')}”"
        return line + f"  → {update.get('route')}"
    if node == "planner":
        plan = "; ".join(update.get("plan", []))
        route = update.get("route")
        extra = f" (reused memory for {update['reused_from_memory']})" if update.get("reused_from_memory") else ""
        return f"plan: {plan}\n      → [bold]{route}[/bold]{extra}"
    if node == "researcher":
        lines = []
        for e in update.get("tool_log", []):
            status = "[green]ok[/green]" if e["ok"] else f"[red]FAILED[/red] {e['error']}"
            retry = f" after {e['attempts']} attempts" if e["attempts"] > 1 else ""
            backend = f" via {e['backend']}" if e["backend"] and e["backend"] != "knowledge_base" else ""
            lines.append(f"🔧 {e['tool']}(query=“{e['args'].get('query', '')}”) → {status}, {e['results']} results{backend}{retry}")
            for w in e.get("warnings", []):
                lines.append(f"   [yellow]↳ {w}[/yellow]")
        return f"pass {update.get('iteration')}:\n      " + "\n      ".join(lines)
    if node == "evaluator":
        route = update.get("route")
        if route == "research_more":
            gaps = [p["sub_question"] for p in update.get("pending_queries", [])]
            return f"[yellow]gaps found[/yellow] in {len(gaps)} sub-question(s) → research again"
        return "coverage sufficient (or iteration limit reached) → respond"
    if node == "responder":
        return f"answer_mode={update.get('answer_mode')}"
    return None


def run_turn(agent: ResearchAgent, query: str, verbose: bool = True) -> None:
    answer = ""
    with console.status("[cyan]Thinking…", spinner="dots"):
        for node, update in agent.stream(query):
            if verbose:
                desc = describe_update(node, update)
                if desc:
                    console.print(f"  [dim cyan]▸ {node:<10}[/dim cyan] {desc}", highlight=False)
            if node == "responder" and update.get("messages"):
                answer = update["messages"][-1].content
    console.print(Panel(Markdown(answer), title="🤖 Research Assistant", border_style="green", padding=(1, 2)))


def show_state(agent: ResearchAgent) -> None:
    s = agent.state()
    table = Table(title=f"Persisted state — thread '{agent.thread_id}'", show_lines=False)
    table.add_column("field", style="cyan")
    table.add_column("value")
    table.add_row("turns", str(s.get("turn", 0)))
    table.add_row("current topic", s.get("topic", ""))
    table.add_row("topics researched", ", ".join(s.get("topics_history", [])))
    table.add_row("messages", str(len(s.get("messages", []))))
    table.add_row("findings in memory", str(len(s.get("knowledge", []))))
    table.add_row("sources", str(len(s.get("sources", {}))))
    table.add_row("tool calls (total)", str(len(s.get("tool_log", []))))
    table.add_row("last plan", "\n".join(s.get("plan", [])))
    console.print(table)


def show_sources(agent: ResearchAgent) -> None:
    sources = sorted(agent.state().get("sources", {}).values(), key=lambda s: s["id"])
    if not sources:
        console.print("No sources yet.")
    for s in sources:
        console.print(f"[{s['id']}] {s['title']} — [link]{s['url']}[/link] [dim]({s['tool']})[/dim]", highlight=False)


def show_tools(agent: ResearchAgent) -> None:
    log = agent.state().get("tool_log", [])
    table = Table(title="Tool-call audit log")
    for col in ("turn", "pass", "tool", "query", "ok", "results", "backend", "ms"):
        table.add_column(col)
    for e in log:
        table.add_row(str(e["turn"]), str(e["iteration"]), e["tool"], e["args"].get("query", "")[:50],
                      "✓" if e["ok"] else "✗", str(e["results"]), e["backend"], str(e["duration_ms"]))
    console.print(table)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LangGraph Research Assistant Agent")
    parser.add_argument("--thread", help="conversation id to create or resume (default: new random id)")
    parser.add_argument("-q", "--query", help="ask a single question and exit")
    parser.add_argument("--offline", action="store_true", help="force deterministic reasoning (ignore LLM_MODEL)")
    parser.add_argument("--web", choices=["auto", "tavily", "wikipedia", "simulated"], help="web search backend")
    parser.add_argument("--db", help="SQLite checkpoint file (default: checkpoints.sqlite)")
    parser.add_argument("--quiet", action="store_true", help="hide the node-by-node trace")
    parser.add_argument("--fault", help='inject a tool failure, e.g. "web_search" (fails once) or "web_search!" (always)')
    args = parser.parse_args(argv)

    if args.offline:
        settings.llm_model = ""
    if args.web:
        settings.web_backend = args.web
    if args.fault:
        settings.fault_injection = args.fault

    checkpointer = sqlite_checkpointer(args.db)
    agent = ResearchAgent(thread_id=args.thread, checkpointer=checkpointer)

    if args.query:
        run_turn(agent, args.query, verbose=not args.quiet)
        return 0

    resumed = agent.state().get("turn", 0)
    console.print(Panel.fit(
        f"[bold]LangGraph Research Assistant[/bold]\n"
        f"thread: [cyan]{agent.thread_id}[/cyan]" + (f"  (resumed — {resumed} earlier turns)" if resumed else "  (new)") + "\n"
        f"reasoning: {'LLM ' + settings.llm_model if settings.llm_model else 'offline (deterministic)'}   "
        f"web search: {settings.web_backend}\n"
        "Type a research question, or /help for commands.",
        border_style="cyan",
    ))

    while True:
        try:
            text = console.input("\n[bold yellow]You ›[/bold yellow] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye! Resume with [cyan]--thread " + agent.thread_id + "[/cyan]")
            return 0
        if text in ("/quit", "/exit"):
            console.print("Bye! Resume with [cyan]--thread " + agent.thread_id + "[/cyan]")
            return 0
        if text == "/help":
            console.print(HELP)
        elif text == "/state":
            show_state(agent)
        elif text == "/sources":
            show_sources(agent)
        elif text == "/tools":
            show_tools(agent)
        elif text == "/history":
            for snap in agent.history()[:15]:
                console.print(f"checkpoint {snap.config['configurable']['checkpoint_id'][:13]}…  next={snap.next}  turn={snap.values.get('turn', 0)}")
        elif text == "/new":
            agent.thread_id = uuid.uuid4().hex[:8]
            console.print(f"Started new thread [cyan]{agent.thread_id}[/cyan]")
        elif text.startswith("/thread"):
            parts = text.split(maxsplit=1)
            if len(parts) == 2:
                agent.thread_id = parts[1].strip()
                console.print(f"Switched to thread [cyan]{agent.thread_id}[/cyan] ({agent.state().get('turn', 0)} turns)")
            else:
                console.print("Usage: /thread <id>")
        elif text.startswith("/"):
            console.print(f"Unknown command {text!r}. Type /help.")
        else:
            try:
                run_turn(agent, text)
            except Exception as exc:  # last-resort guard: never lose the session to a crash
                console.print(f"[red]Unexpected error:[/red] {exc}. Your conversation state is saved; try again.")


if __name__ == "__main__":
    sys.exit(main())
