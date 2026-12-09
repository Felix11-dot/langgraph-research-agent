"""Offline reasoning policy: intent, follow-up rewriting, planning, coverage."""

from __future__ import annotations

import pytest

from research_agent import heuristics as H


@pytest.mark.parametrize(
    "query, topic, intent, expected_standalone, expected_topic",
    [
        ("What is LangGraph?", "", "new_topic", "What is LangGraph?", "LangGraph"),
        ("What are its main limitations?", "LangGraph", "follow_up", "What are LangGraph's main limitations?", "LangGraph"),
        ("What about CrewAI?", "LangGraph", "follow_up", "How does CrewAI compare with LangGraph?", "CrewAI"),
        ("What is RAG and why is it useful?", "LangGraph", "new_topic", "What is RAG and why is it useful?", "RAG"),
        ("What sources did you use?", "LangGraph", "meta", "What sources did you use?", "LangGraph"),
    ],
)
def test_classify_intent(query, topic, intent, expected_standalone, expected_topic):
    assert H.classify_intent(query, topic) == (intent, expected_standalone, expected_topic)


def test_extract_topic_strips_question_scaffolding():
    assert H.extract_topic("How does LangGraph handle state?") == "LangGraph"
    assert H.extract_topic("What are the latest trends in AI for manufacturing?") == "AI for manufacturing"
    assert H.extract_topic("What are LangGraph's limitations?") == "LangGraph"


def test_plan_for_comparison_and_new_topic():
    assert H.make_plan("LangGraph vs CrewAI", "LangGraph", "new_topic") == [
        "What is LangGraph?", "What is CrewAI?", "How does LangGraph compare with CrewAI?",
    ]
    plan = H.make_plan("What is retrieval-augmented generation?", "retrieval-augmented generation", "new_topic")
    assert len(plan) == 3 and plan[0] == "What is retrieval-augmented generation?"


def test_tool_policy_adds_web_for_time_sensitive_or_second_pass():
    assert [c["name"] for c in H.choose_tool_calls("What is MES?", 0)] == ["search_documents"]
    assert [c["name"] for c in H.choose_tool_calls("latest RAG news", 0)] == ["search_documents", "web_search"]
    assert [c["name"] for c in H.choose_tool_calls("What is MES?", 1)] == ["search_documents", "web_search"]


def test_focused_coverage_requires_subject_match():
    q = "How does predictive maintenance work?"
    on_topic = "Predictive maintenance works by streaming sensor readings into models."
    off_topic = "Each LangGraph node does some work and updates the state."
    assert H.focused_coverage(q, "predictive maintenance", on_topic) == 1.0
    assert H.focused_coverage(q, "predictive maintenance", off_topic) == 0.0


def test_find_gaps_flags_uncovered_sub_questions():
    finding = {"sub_question": "What is MES?", "url": "u", "title": "MES", "text": "MES tracks production.", "tool": "t", "coverage": 1}
    assert H.find_gaps(["What is MES?", "How is MES priced?"], [finding], "MES") == ["How is MES priced?"]
