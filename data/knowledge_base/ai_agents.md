# AI Agents

## Overview
An AI agent is a system that uses a large language model to decide which actions to take in order to reach a goal. Unlike a single prompt and response, an agent works in a loop: it observes the current situation, reasons about what to do next, takes an action such as calling a tool, and uses the result to decide its next step.

## How agents work
Most agents follow a perceive, reason and act cycle. The ReAct pattern interleaves reasoning traces with actions, so the model explains its thinking, calls a tool, reads the observation and continues. Planner-executor designs split the work: a planner breaks a goal into sub-tasks and an executor carries them out. Reflection adds a step where the agent critiques its own output and decides whether more work is needed.

## Components of an agent
A typical agent has four components: a language model that reasons, a set of tools it can call, memory that stores conversation history and intermediate results, and a control loop that decides when to stop. Short-term memory holds the current conversation, while long-term memory stores facts across sessions, often in a database or vector store.

## Use cases
AI agents are used for research assistance, customer support, coding assistants, data analysis and workflow automation. In enterprises they automate repetitive back-office work such as processing purchase orders, reconciling inventory and generating reports.

## Challenges and limitations
Agents can hallucinate facts, choose the wrong tool, or get stuck in loops. They are harder to evaluate than single model calls because behaviour depends on many steps. Production agents therefore need guardrails such as iteration limits, input validation, error handling around tool calls, source citation and human approval for high-impact actions. Cost and latency also grow with the number of model calls per task.
