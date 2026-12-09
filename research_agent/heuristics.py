"""Offline reasoning policy.

When no LLM is configured (or the LLM call fails), these deterministic functions make
the agent's decisions instead: classify intent, resolve follow-ups, plan sub-questions,
choose tools, judge coverage and write a cited answer. They mirror the LLM functions in
`llm.py` one-for-one, so the graph is identical in both modes and is testable offline.
"""

from __future__ import annotations

import itertools
import re
from typing import Callable

from .config import settings
from .state import Finding
from .text import coverage, split_sentences, tokenize

_call_ids = itertools.count(1)
NOT_FOUND = "I could not find reliable evidence for this in the available sources."

# --------------------------------------------------------------------------- intent

META_RE = re.compile(
    r"\b(what|which) (sources|references)\b|\bsummari[sz]e (our|the|this) (conversation|chat|discussion)\b"
    r"|\bwhat (have|did) we (discuss|talk about|cover|research)\b|\bconversation history\b",
    re.I,
)
WHAT_ABOUT_RE = re.compile(r"^\s*(?:and\s+)?(?:what|how) about\s+(.+?)\s*\??\s*$", re.I)
FOLLOW_UP_STARTERS = (
    "and ", "also", "tell me more", "more on", "more about", "elaborate", "why", "go deeper",
    "expand", "what else", "can you expand", "what are its", "how does it", "how do they",
)
DEFINITION_RE = re.compile(r"^\s*(what|who)\s+(is|are)\s+(?!the\s+(latest|benefits|main|key))", re.I)
PRONOUN_RE = re.compile(r"\b(its|it|they|them|their|this|these|those)\b", re.I)
TIME_SENSITIVE_RE = re.compile(r"\b(latest|recent|recently|news|current|currently|today|trend|trends|20\d\d|new|upcoming)\b", re.I)
COMPARE_RE = re.compile(
    r"(?:difference between|compare)\s+(.+?)\s+(?:and|with|to)\s+(.+?)\s*\??$"
    r"|^(?:how does\s+)?(.+?)\s+(?:vs\.?|versus|compared? (?:with|to))\s+(.+?)\s*\??$",
    re.I,
)

_LEADING = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+|i want to know\s+|i'd like to know\s+)*"
    r"(?:research|explain|describe|compare|summari[sz]e|tell me about|tell me|give me an overview of|overview of|"
    r"what is|what are|what's|who is|how does|how do|how can|how is|how are|why is|why do|why does)?\s*",
    re.I,
)
_LEADING_NOUNS = re.compile(
    r"^(?:the|a|an|benefits of|advantages of|limitations of|role of|basics of|use cases of|history of|"
    r"(?:latest|recent|current|new|key|main)?\s*(?:trends|developments|advances|news|state)\s+(?:in|of|on))\s+",
    re.I,
)
_TOPIC_CUT = re.compile(
    r"(?:'s\b|\s+(?:and|vs\.?|versus|compared|work|works|handle|handles|manage|manages|use|uses|"
    r"help|helps|differ|differs|improve|improves|is|are|can|does)\b).*$",
    re.I,
)


def extract_topic(query: str) -> str:
    """Pull a short topic phrase out of a question ("How does LangGraph handle state?" -> "LangGraph")."""
    text = _LEADING.sub("", query.strip()).strip(" ?.!")
    for _ in range(2):
        text = _LEADING_NOUNS.sub("", text)
    cut = _TOPIC_CUT.sub("", text).strip(" ,?.!")
    return cut or text or query.strip(" ?.!")


def parse_comparison(text: str) -> tuple[str, str] | None:
    m = COMPARE_RE.search(text.strip())
    if not m:
        return None
    a, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    a = extract_topic(a) if a else a
    return (a.strip(" ?"), b.strip(" ?")) if a and b else None


def resolve_follow_up(query: str, topic: str) -> str:
    """Rewrite a follow-up so it stands alone, e.g. "What are its limits?" -> "What are LangGraph's limits?"."""

    def repl(m: re.Match) -> str:
        word = m.group(1).lower()
        return f"{topic}'s" if word in ("its", "their") else topic

    resolved = PRONOUN_RE.sub(repl, query, count=2)
    if topic.lower() not in resolved.lower():
        resolved = f"{resolved.rstrip(' ?.')} about {topic}?"
    return resolved


def classify_intent(query: str, current_topic: str) -> tuple[str, str, str]:
    """Return (intent, standalone_query, topic) for this turn."""
    if META_RE.search(query):
        return "meta", query, current_topic

    if current_topic:
        m = WHAT_ABOUT_RE.match(query)
        if m and not PRONOUN_RE.fullmatch(m.group(1).strip()):
            # "What about CrewAI?" -> compare the new subject with the previous topic.
            new_subject = m.group(1).strip(" ?")
            return "follow_up", f"How does {new_subject} compare with {current_topic}?", new_subject

        lowered = query.lower().strip()
        candidate = extract_topic(query)
        new_terms = set(tokenize(candidate)) - set(tokenize(current_topic))
        is_follow_up = (
            lowered.startswith(FOLLOW_UP_STARTERS)
            or len(tokenize(query)) <= 1
            # A pronoun only signals a follow-up if the query does not name a new subject:
            # "What are its limits?" -> follow-up; "What is RAG and why is it useful?" -> new topic.
            or (PRONOUN_RE.search(query) is not None and (PRONOUN_RE.search(candidate) is not None or not new_terms))
        )
        if not is_follow_up and not new_terms:
            # Same subject as before, asked explicitly ("What are LangGraph's limitations?").
            return "follow_up", query, current_topic
        if is_follow_up:
            return "follow_up", resolve_follow_up(query, current_topic), current_topic

    return "new_topic", query, extract_topic(query)


# --------------------------------------------------------------------------- planning


_IMPERATIVE = re.compile(r"^(?:please\s+)?(?:research|tell me about|explain|describe|look into|find out about|investigate)\s+", re.I)


def _looks_plural(phrase: str) -> bool:
    last = phrase.split()[-1].lower() if phrase.split() else ""
    return last.endswith("s") and not last.endswith(("ss", "is", "us")) and len(last) > 3


def make_plan(standalone: str, topic: str, intent: str) -> list[str]:
    """Decompose the query into at most `max_sub_questions` sub-questions."""
    comparison = parse_comparison(standalone)
    if comparison:
        a, b = comparison
        def what(x: str) -> str:
            return f"What {'are' if _looks_plural(x) else 'is'} {x}?"

        subs = [what(a), what(b), f"How {'do' if _looks_plural(a) else 'does'} {a} compare with {b}?"]
    elif intent == "follow_up":
        subs = [standalone]  # follow-ups are already narrow
    else:
        # Imperatives make poor headings: "Research LangGraph and ..." -> "LangGraph and ...?"
        heading = _IMPERATIVE.sub("", standalone).strip()
        standalone = (heading[0].upper() + heading[1:]) if heading else standalone
        is_, does = ("are", "do") if _looks_plural(topic) else ("is", "does")
        subs = [standalone, f"What {is_} {topic}?", f"How {does} {topic} work?", f"What are the benefits and limitations of {topic}?"]
        if TIME_SENSITIVE_RE.search(standalone):
            subs.insert(1, f"What are the latest developments in {topic}?")

    seen, plan = set(), []
    for s in subs:
        key = " ".join(sorted(set(tokenize(s))))
        if key and key not in seen:
            seen.add(key)
            plan.append(s)
    return plan[: settings.max_sub_questions]


# --------------------------------------------------------------------------- tool choice


def choose_tool_calls(sub_question: str, iteration: int) -> list[dict]:
    """Decide which tools to call for one sub-question (same shape as LLM tool_calls).

    Policy: the internal document library is the default source; the web is added for
    time-sensitive questions, comparisons, and any follow-up research pass (iteration > 0)
    where the first pass left gaps.
    """
    calls = [{"name": "search_documents", "args": {"query": sub_question}, "id": f"call_{next(_call_ids)}"}]
    if TIME_SENSITIVE_RE.search(sub_question) or parse_comparison(sub_question) or iteration > 0:
        calls.append({"name": "web_search", "args": {"query": sub_question}, "id": f"call_{next(_call_ids)}"})
    return calls


# --------------------------------------------------------------------------- evaluation


def best_coverage(sub_question: str, findings: list[Finding]) -> float:
    return max((coverage(sub_question, f"{f['title']} {f['text']}") for f in findings), default=0.0)


def _split_terms(question: str, topic: str) -> tuple[set[str], set[str]]:
    """Split a question's content words into (anchor, focus).

    anchor = words naming the subject (shared with the topic), e.g. {"predictive", "maintenance"}
    focus  = what is being asked about it, e.g. {"work"} for "How does predictive maintenance work?"
    """
    terms = set(tokenize(question))
    anchor = terms & set(tokenize(topic))
    focus = terms - anchor
    return anchor, (focus or terms)


def focused_coverage(question: str, topic: str, text: str, title: str = "") -> float:
    """How well `text` answers `question`, in 0..1.

    The passage must first be *about* the subject (at least half the anchor words present);
    then the score is the fraction of focus words it contains. This stops a passage that
    merely shares the word "work" or "benefits" from counting as an answer.
    """
    anchor, focus = _split_terms(question, topic)
    # Only the section heading ("WMS", "Limitations") counts, not the whole document title,
    # so sections of "ERP, MES and WMS" are not all treated as being about WMS.
    words = set(tokenize(f"{title.split(' — ')[-1]} {text}"))
    if anchor and len(anchor & words) / len(anchor) < 0.66:
        return 0.0
    if DEFINITION_RE.match(question) and (anchor == focus or not anchor):
        # "What is X?": the passage *title* must be about X (an overview of X, not a
        # passage that merely mentions X in passing).
        title_words = set(tokenize(title.split(" — ")[-1] + " " + text.split(". ")[0])) if title else words
        return len(focus & title_words) / len(focus) if focus else 0.0
    return len(focus & words) / len(focus) if focus else 0.0


def find_gaps(plan: list[str], findings: list[Finding], topic: str, threshold: float | None = None) -> list[str]:
    """Sub-questions whose best evidence covers less than the threshold of their focus terms."""
    threshold = settings.coverage_threshold if threshold is None else threshold
    gaps = []
    for q in plan:
        best = max((focused_coverage(q, topic, f["text"], f["title"]) for f in findings if f["sub_question"] == q), default=0.0)
        if best < threshold:
            gaps.append(q)
    return gaps


def refine_query(gap: str, topic: str) -> str:
    """Re-phrase an unanswered sub-question for a second research pass."""
    missing = [t for t in tokenize(gap) if t not in set(tokenize(topic))]
    return f"{topic} {' '.join(missing)}".strip() if missing else f"{topic} overview"


# --------------------------------------------------------------------------- synthesis


def relevant_memory(sub_question: str, topic: str, knowledge: list[Finding], k: int = 3) -> list[Finding]:
    """Rank previously gathered findings against a new sub-question (used for memory answers)."""
    scored = sorted(knowledge, key=lambda f: focused_coverage(sub_question, topic, f["text"], f["title"]), reverse=True)
    picked = [f for f in scored[:k] if focused_coverage(sub_question, topic, f["text"], f["title"]) > 0]
    return [dict(f, sub_question=sub_question) for f in picked]  # type: ignore[misc]


def synthesize_answer(topic: str, plan: list[str], findings: list[Finding], cite: Callable[[Finding], int]) -> str:
    """Extractive answer: for each sub-question pick the most relevant sentences and cite them.

    `cite(finding)` returns the citation number for a finding's source; numbers are assigned
    lazily so only sources that actually appear in the answer get a number.
    """
    used_sentences: set[str] = set()
    sections: list[str] = []
    for sub_q in plan:
        q_terms = set(tokenize(sub_q))
        anchor, focus = _split_terms(sub_q, topic)
        is_definition = bool(DEFINITION_RE.match(sub_q))
        candidates: list[tuple[float, str, Finding]] = []
        for f in findings:
            if f["sub_question"] != sub_q or focused_coverage(sub_q, topic, f["text"], f["title"]) == 0:
                continue  # skip passages that are not about this sub-question's subject
            # Use the section heading ("Overview", "Limitations"...), not the whole document title.
            title_terms = set(tokenize(f["title"].split(" — ")[-1]))
            for pos, sentence in enumerate(split_sentences(f["text"])):
                s_terms = set(tokenize(sentence))
                # The passage title counts too: a sentence under "How it works" answers "how does X work".
                focus_hit = len(focus & (s_terms | title_terms)) / (len(focus) or 1)
                if focus_hit == 0:
                    continue  # never pad an answer with sentences off the question's focus
                # Focus words first, then any query word in the sentence itself, plus a small
                # bonus for a passage's opening (usually definitional) sentence.
                score = (
                    focus_hit
                    + 0.25 * len(q_terms & s_terms) / (len(q_terms) or 1)
                    # Heading names what is being asked ("Limitations", "How it works")...
                    + (0.6 if (focus - anchor) & title_terms else 0)
                    # ...or, for "What is X?", the passage is an overview/definition.
                    + (0.3 if is_definition and title_terms & {"overview", "definition", "introduction"} else 0)
                    + (0.15 if pos == 0 else 0)
                )
                candidates.append((score, sentence, f))
        candidates.sort(key=lambda c: c[0], reverse=True)

        bullets = []
        for _, sentence, finding in candidates:
            if sentence in used_sentences:
                continue
            used_sentences.add(sentence)
            bullets.append(f"- {sentence} [{cite(finding)}]")
            if len(bullets) == 2:
                break
        if not bullets:
            bullets = [f"- {NOT_FOUND}"]
        sections.append(f"**{sub_q}**\n" + "\n".join(bullets))

    return f"Here is what I found on **{topic}**:\n\n" + "\n\n".join(sections)
