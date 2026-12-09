"""Small, dependency-free text utilities: tokenisation, BM25 ranking, sentence splitting.

Implementing BM25 here (instead of pulling in a vector DB) keeps the project light and
fully offline while still giving real relevance ranking for the retrieval tools.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    it its this that these those they them their there here what which who whom whose how why
    when where do does did done can could should would will shall may might must has have had
    i you he she we me my our your his her about into over under than then so such not no
    also very more most much many some any each other just only own same too up down out
    tell explain describe give show me please research find information main key between""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def stem(token: str) -> str:
    """Very light stemming so 'agents'/'agent' and 'limitations'/'limitation' match."""
    for suffix in ("ies", "es", "s"):
        if len(token) > 4 and token.endswith(suffix):
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


# --------------------------------------------------------------------------- acronyms
# Learned from the corpus: "warehouse management system (WMS)" -> wms = warehouse management system.
# Expanding acronyms at tokenisation time lets "WMS" in a question match the spelled-out
# form in a passage (and vice versa) without any embeddings.
_ACRONYM_DEF_RE = re.compile(r"((?:[A-Za-z][\w-]*[\s-]+){1,5}[A-Za-z][\w-]*)\s+\(([A-Z]{2,6})\)")
_acronyms: dict[str, list[str]] | None = None


def _load_acronyms() -> dict[str, list[str]]:
    from .config import settings  # local import keeps text.py importable on its own

    found: dict[str, list[str]] = {}
    sources = [p.read_text(encoding="utf-8") for p in sorted(settings.knowledge_base_dir.glob("*.md"))]
    if settings.web_corpus_path.exists():
        sources.append(settings.web_corpus_path.read_text(encoding="utf-8"))
    for text in sources:
        for phrase, acronym in _ACRONYM_DEF_RE.findall(text):
            words = _TOKEN_RE.findall(phrase.lower())[-len(acronym):]
            # Accept only if the initials really spell the acronym (avoids false matches).
            if "".join(w[0] for w in words) == acronym.lower():
                found.setdefault(acronym.lower(), [stem(w) for w in words])
    return found


def acronyms() -> dict[str, list[str]]:
    global _acronyms
    if _acronyms is None:
        try:
            _acronyms = _load_acronyms()
        except OSError:
            _acronyms = {}
    return _acronyms


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    out = [stem(t) for t in tokens]
    expansions = acronyms()
    for t in tokens:
        if t in expansions:
            out.extend(expansions[t])
    return out


def coverage(query: str, text: str) -> float:
    """Fraction of the query's content words that appear in `text` (0..1).

    Easier to reason about than raw BM25 scores, so it is used for the
    agent's "is this sub-question answered?" decisions.
    """
    q = set(tokenize(query))
    if not q:
        return 0.0
    return len(q & set(tokenize(text))) / len(q)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text.strip()) if len(s.strip()) > 20]


@dataclass
class Doc:
    """One searchable unit (a knowledge-base section or a web result)."""

    title: str
    url: str
    text: str


class BM25Index:
    """Okapi BM25 over a list of Docs."""

    def __init__(self, docs: list[Doc], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        # Index title + text so headings help ranking.
        self._tfs = [Counter(tokenize(f"{d.title} {d.text}")) for d in docs]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        self._avg = (sum(self._lens) / len(self._lens)) if docs else 0.0
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[Doc, float]]:
        terms = tokenize(query)
        scored: list[tuple[Doc, float]] = []
        for doc, tf, length in zip(self.docs, self._tfs, self._lens):
            score = 0.0
            for t in terms:
                if t not in tf:
                    continue
                freq = tf[t]
                denom = freq + self.k1 * (1 - self.b + self.b * length / (self._avg or 1))
                score += self._idf.get(t, 0.0) * freq * (self.k1 + 1) / denom
            if score > 0:
                scored.append((doc, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
