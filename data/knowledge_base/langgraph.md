# LangGraph

## Overview
LangGraph is an open-source library from the LangChain team for building stateful, multi-step applications with large language models. Instead of a fixed chain of calls, an application is modelled as a graph: nodes are Python functions that read and update a shared state, and edges decide which node runs next. This makes LangGraph well suited to agents that loop, branch, retry and call tools.

## How it works
A LangGraph application is defined with a StateGraph. The developer declares a state schema, usually a TypedDict, adds nodes with add_node, and connects them with add_edge or add_conditional_edges. Each node receives the current state and returns a partial update, which LangGraph merges into the state. Reducers such as add_messages control how a field is merged, for example by appending new chat messages instead of overwriting the list. The graph is compiled into a runnable that supports invoke, stream and async execution.

## Conditional edges
Conditional edges let the graph branch at runtime. A routing function inspects the state and returns the name of the next node, which is how an agent decides whether to call a tool, ask for more information, loop back for another research pass, or finish. Combined with cycles, conditional edges allow reflection loops such as plan, act, evaluate and repeat.

## State persistence and memory
LangGraph persists state through checkpointers. When a graph is compiled with a checkpointer such as MemorySaver, SqliteSaver or PostgresSaver, a snapshot of the state is saved after every step and keyed by a thread_id. Invoking the graph again with the same thread_id resumes the conversation with all previous state, which gives an agent multi-turn memory. Checkpoints also enable time travel, debugging of earlier steps and human-in-the-loop interrupts.

## Benefits
The main benefits of LangGraph are explicit control flow, fine-grained state management, built-in persistence, streaming of intermediate steps and support for human-in-the-loop approval. Because every step is a plain function, graphs are easy to test and observe, and they integrate with LangSmith for tracing.

## Limitations
LangGraph has a steeper learning curve than simple chains because developers must design the state schema and routing logic themselves. Graphs with many cycles can become hard to reason about, and an agent can loop forever unless iteration limits or a recursion limit are set. The library has also evolved quickly, so older tutorials may use outdated APIs.
