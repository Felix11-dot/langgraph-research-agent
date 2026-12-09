# Research Assistant Agent (LangGraph)

A multi-turn research assistant built with **LangGraph**. Give it a topic: it plans sub-questions, picks tools through function calling, checks whether the evidence covers each sub-question (and researches again if not), then writes an answer **with numbered citations**. Conversation state lives in a **SQLite checkpointer**, so follow-ups like *"What are its limitations?"* still work after the program restarts.

It runs **with no API keys at all**, using deterministic offline reasoning, a local document library and simulated web search. Set `LLM_MODEL` to switch the reasoning to a real LLM (OpenAI, Gemini, Anthropic…) through the same graph.

![Architecture](docs/architecture.png)

## How it meets the brief

| Requirement | Where |
|---|---|
| Takes a research topic as input | `main.py` CLI → `intake` node |
| ≥ 2 tools | `web_search` (Tavily → Wikipedia → simulated) and `search_documents` (BM25 over local docs), see `research_agent/tools/` |
| Keeps conversation state across turns | `ResearchState` + `SqliteSaver` keyed by `thread_id`; pronoun follow-ups, per-sub-question memory reuse, stable citation numbers |
| Provides sources | Every bullet cites `[n]`; a **Sources** list is appended; `/sources` lists everything |
| ≥ 3 distinct nodes | 5 nodes: `intake`, `planner`, `researcher`, `evaluator`, `responder` |
| Conditional edges based on agent decisions | `intake` → skip research (invalid input / meta question); `planner` → answer from memory; `evaluator` → research again (bounded reflection loop) |
| Proper state management | Typed state with reducers (`add_messages`, `operator.add`); per-turn fields reset, session fields accumulate (`research_agent/state.py`) |
| Simple tool/function-calling mechanism | `@tool` schemas → `llm.bind_tools()` (LLM mode) or the offline policy, both emitting standard `tool_calls`, run by `executor.py` (validation, parallel, timeout, retry, audit log) |
| State persistence between interactions | `checkpoints.sqlite`; resume with `--thread <id>`; tested across process restarts |
| Handles errors gracefully | Empty/oversized input, unknown tool, bad arguments, tool timeout/exception (retry → fallback backend → continue with other sources), LLM failure (falls back to offline reasoning), loop limits |

## Quick start

```bash
git clone <this-repo> && cd research-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                 # interactive chat (offline mode, works immediately)
python demo.py --pause         # scripted demo of every feature (good for recording)
pytest -q                      # 32 tests
```

### Optional: use a real LLM and live web search

```bash
cp .env.example .env
pip install langchain-openai          # or langchain-google-genai / langchain-anthropic
# in .env:
#   LLM_MODEL=openai:gpt-4o-mini       (or google_genai:gemini-2.0-flash, anthropic:claude-3-5-haiku-latest)
#   OPENAI_API_KEY=...
#   TAVILY_API_KEY=...                 (optional; without it, web search uses Wikipedia, then the simulated corpus)
python main.py
```

Every LLM step has a fallback. If a call fails (bad key, outage, malformed output), that node uses the offline policy for the step and the answer carries a note saying so.

## Using the CLI

```
python main.py [--thread ID] [-q "question"] [--offline] [--web auto|tavily|wikipedia|simulated]
               [--db FILE] [--quiet] [--fault web_search | web_search!]
```

Example session:

```
You › Research LangGraph and how it manages state for AI agents
  ▸ intake     intent=new_topic  mode=offline  → planner
  ▸ planner    plan: LangGraph and how it manages state for AI agents; What is LangGraph?; How does LangGraph work?  → research
  ▸ researcher pass 1:  🔧 search_documents(...) → ok, 3 results  (×3)
  ▸ evaluator  coverage sufficient → respond
  ▸ responder  answer_mode=researched
╭─ 🤖 Research Assistant ─╮  …cited answer…  Sources: [1] LangGraph — State persistence and memory …

You › What are its main limitations?          # "its" → LangGraph (from saved state)
You › How does it persist state?              # answered from memory, no tool calls
You › What about CrewAI?                      # comparison plan, reuses earlier findings
You › What sources did you use?               # answered straight from state
```

Commands inside the chat: `/state`, `/sources`, `/tools` (tool-call audit log), `/history` (checkpoints), `/new`, `/thread <id>`, `/help`, `/quit`.
Quit and run `python main.py --thread <id>` later; the conversation carries on from where it stopped.

## How it works

| Node | Responsibility |
|---|---|
| `intake` | Validates input, resets per-turn fields, classifies intent (`new_topic` / `follow_up` / `meta` / `invalid`), rewrites follow-ups into standalone questions using the saved topic |
| `planner` | Splits the question into ≤ 3 sub-questions. For each one, checks whether findings from earlier turns already answer it; only the gaps are researched (if none, it routes straight to `responder`) |
| `researcher` | For each pending query the agent chooses tools (LLM `bind_tools` or offline policy). `executor.py` runs the calls in parallel with schema validation, timeouts and retries, and turns the results into findings |
| `evaluator` | Reflection step: is every sub-question covered? If not, it rewrites the gaps and loops back to `researcher`, at most `MAX_RESEARCH_ITERATIONS` times, with `recursion_limit` as a backstop |
| `responder` | Writes the answer with `[n]` citations (LLM, or an extractive summary offline), appends the sources, adds notes about failures or memory use, and saves findings to long-term memory |

**Two reasoning modes, one graph.** Each decision (intent, plan, tool choice, coverage check, answer) has an LLM implementation (`llm.py`) and a deterministic one (`heuristics.py`). The graph doesn't change between modes, which makes it testable offline and lets it keep working through LLM outages.

**Tools.** `search_documents` runs BM25 over `data/knowledge_base/*.md`, split into sections, each with a citable `kb://file.md#section` URL. `web_search` tries Tavily, then Wikipedia, then a simulated corpus (`data/web_corpus.json`, labelled `[Simulated web]` with `sim://` URLs so it is never mistaken for a real page). To change what the agent knows offline, add Markdown files to the knowledge base.

## Project structure

```
research_agent/
  graph.py         StateGraph wiring, conditional edges, SQLite checkpointer, ResearchAgent wrapper
  nodes.py         intake / planner / researcher / evaluator / responder + routing functions
  state.py         ResearchState (typed state, reducers, field lifetimes)
  executor.py      tool-calling mechanism: validation, parallelism, timeout, retry, fault injection
  tools/           @tool definitions, knowledge-base (BM25) and web-search backends
  llm.py           optional LLM reasoning (structured output + native tool calling)
  heuristics.py    offline reasoning policy (intent, planning, tool policy, coverage, synthesis)
  text.py          tokenisation, BM25, acronym expansion
  config.py        settings from environment / .env
data/              knowledge base (Markdown) + simulated web corpus
tests/             32 tests: tools, heuristics, graph flows, persistence, errors, LLM mode
docs/              WRITEUP.md (design write-up), architecture diagram, demo transcript
main.py            interactive CLI          demo.py   scripted demo
```

## Testing

```bash
pytest -q
```

The suite covers tool ranking and fallbacks, every executor error path, intent and follow-up resolution, graph structure (nodes and conditional edges), a 4-turn conversation (follow-up → memory route with zero tool calls → meta question), the reflection loop, thread isolation, **persistence across a simulated restart**, invalid input, a permanent tool outage, and answer-quality regressions. In LLM mode, `test_llm_integration.py` drives a real `ChatOpenAI` client against a local OpenAI-compatible mock server: structured outputs, native tool calls and a cited answer. It is skipped if `langchain-openai` isn't installed.

## Known limitations

- Offline reasoning is lexical (BM25 plus keyword coverage), so paraphrases with no shared words can be missed. LLM mode handles semantics better.
- The bundled knowledge base is small and curated for the demo topics (agents, LangGraph, RAG, manufacturing systems). Questions outside it rely on web search.
- The SQLite checkpointer suits a single user. A multi-user deployment would use `PostgresSaver`.

More detail on design decisions, trade-offs and future work is in [`docs/WRITEUP.md`](docs/WRITEUP.md).
