# Multi-Agent Systems

## Overview
A multi-agent system splits a complex task across several specialised agents that cooperate. Each agent has its own instructions and tools, for example a researcher, a writer and a reviewer, and a coordinator decides which agent acts next.

## Architectures
Common architectures include the supervisor pattern, where a central agent routes work to worker agents; hierarchical teams, where supervisors manage other supervisors; and network or swarm designs, where agents hand off directly to one another. LangGraph models each agent as a node or subgraph, while frameworks such as CrewAI and AutoGen provide higher-level abstractions for roles and conversations.

## CrewAI compared with LangGraph
CrewAI focuses on role-based crews where agents are described by a role, goal and backstory, which makes simple collaborations quick to set up. LangGraph is lower level: it exposes the state and the graph explicitly, which gives more control over branching, persistence and error handling at the cost of more code.

## Benefits
Specialisation keeps prompts short and focused, makes components reusable and allows different models to be used for different steps.

## Limitations
Coordination adds overhead, more model calls increase cost and latency, and errors can propagate between agents. Clear interfaces and shared state are essential.
