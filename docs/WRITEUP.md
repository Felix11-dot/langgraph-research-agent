# Research Assistant Agent with LangGraph — Write-up

## 1. Architecture

![Architecture diagram](architecture.png)

The agent is a `StateGraph` with five nodes and three conditional edges. A shared, typed `ResearchState` flows through it and is checkpointed to SQLite after every node, keyed by `thread_id`.

- **intake** validates the input, classifies intent (new topic / follow-up / meta / invalid) and rewrites follow-ups ("What are *its* limitations?") into standalone questions using the saved topic. *Conditional edge:* invalid input or a question about the conversation goes straight to `responder`.
- **planner** splits the question into ≤ 3 sub-questions and checks each against findings from earlier turns. *Conditional edge:* if memory covers everything, it skips the tools; otherwise it researches only the gaps.
- **researcher** chooses tools per sub-question through function calling and runs them in parallel.
- **evaluator** is a reflection step that checks coverage. *Conditional edge:* if gaps remain and the iteration limit allows, it loops back with rewritten queries.
- **responder** writes the cited answer and saves the findings to memory.

## 2. Design decisions and trade-offs

**An explicit graph instead of a prebuilt ReAct agent.** A single "LLM + tools" loop is less code, but its control flow is implicit and hard to test. Separate plan / research / evaluate / respond nodes make every decision visible (the CLI prints each one), unit-testable, and bounded (`MAX_RESEARCH_ITERATIONS` plus LangGraph's `recursion_limit`). *Trade-off:* more code and more routing logic to maintain.

**Two reasoning modes behind the same nodes.** Every decision has an LLM implementation (structured output and `bind_tools`) and a deterministic one. The agent runs with zero API keys, the test suite is fast and deterministic, and an LLM outage downgrades the agent to offline rules instead of crashing it. *Trade-off:* offline reasoning is lexical and less fluent than an LLM. I accepted that in exchange for reliability and testability.

**Tool calling through one mechanism.** Tools are LangChain `@tool`s, so the same JSON schemas are sent to the model and used to validate arguments. Both the LLM and the offline policy emit standard `tool_calls`, and my own executor runs them with validation, parallelism, timeouts, retries and an audit log. I chose this over the prebuilt `ToolNode` to get explicit control over error handling and observability.

**State design.** Fields are either *per-turn* (plan, findings, iteration, errors), which `intake` resets, or *session* (messages, topic, knowledge, sources, tool log), which accumulate through reducers. `messages` holds only the user/assistant exchange, while tool traffic goes to `tool_log`. This keeps LLM prompts short. Findings are stored as structured `knowledge`, so later turns can reuse evidence at the level of a single sub-question, and citation numbers stay stable across the whole conversation.

**Retrieval.** I implemented BM25 directly over Markdown sections rather than adding a vector database, so the project has no infrastructure dependencies and its rankings are explainable. *Trade-off:* weaker semantic recall, which I partly offset with acronym expansion (see §4). Web search degrades in steps: Tavily, then Wikipedia, then a simulated corpus.

**Persistence.** `SqliteSaver` lets a conversation survive restarts with no extra infrastructure. In production I would use `PostgresSaver` for concurrent users.

## 3. Error handling

The agent handles each of these without crashing:

- empty or oversized input (polite message, no research)
- unknown tool or invalid arguments (validated before execution)
- tool exceptions and timeouts (retry, then the next search backend, then continue with the remaining sources and tell the user)
- LLM failures (fall back to offline reasoning for that step)
- endless loops (iteration cap plus recursion limit)

A `FAULT_INJECTION` setting simulates a tool outage for the demo and the tests.

## 4. A challenge I faced

The hardest problem was **deciding offline whether a passage actually answers a sub-question**. My first coverage check counted shared keywords, and it failed in subtle ways. "How does *predictive maintenance* work?" was marked as answered by a LangGraph passage containing the word "work". "What is a *WMS*?" missed the passage that spells out "warehouse management system". Both errors were invisible in the code; I found them by reading the answers and checking which sources they cited.

I fixed it in three steps:

1. Each question is split into **anchor** words (the subject, shared with the topic) and **focus** words (what is being asked). A passage must first match the subject, and only then do focus words count.
2. Only the section heading counts toward a match, not the whole document title, so every section of a multi-topic document isn't treated as relevant.
3. **Acronym expansions** ("warehouse management system (WMS)") are learned from the corpus when it loads, so "WMS" and its long form match each other.

I then added regression tests that check *which* section each answer cites. One of them later caught a ranking tweak that made "How does RAG work?" cite the *Benefits* section (which happens to say "works with private data") instead of *How RAG works*. The lesson: in agent systems, answer quality needs tests just like code does.

## 5. What I would improve with more time

1. **Hybrid retrieval:** add embeddings and a re-ranker next to BM25, and load real company documents (PDFs, ERP exports).
2. **Evaluation:** a small benchmark of questions with expected sources, scored on retrieval relevance and answer faithfulness with an LLM judge, plus LangSmith tracing.
3. **Human in the loop:** use LangGraph `interrupt()` to let the user approve or edit the research plan before tools run. This matters for enterprise actions such as creating purchase orders.
4. **Long conversations:** summarise old messages, and add a cross-thread long-term memory store.
5. **Richer tools and UI:** a page fetcher, an arXiv search tool, async streaming of tokens, and a small web front-end.
