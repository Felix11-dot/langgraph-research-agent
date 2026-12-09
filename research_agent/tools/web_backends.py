"""Web-search tool backends with an automatic fallback chain.

Backends (tried in order for WEB_SEARCH_BACKEND=auto):
  1. Tavily     - real web search API (needs TAVILY_API_KEY)
  2. Wikipedia  - free public API, no key required
  3. Simulated  - BM25 over data/web_corpus.json; always available offline

If a backend raises (network down, rate-limited, bad key...) the next one is tried and a
warning is recorded, so a single failing provider never crashes the agent.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

from ..text import BM25Index, Doc

USER_AGENT = "SuduResearchAgent/1.0 (educational project)"


class SearchBackendError(RuntimeError):
    """Raised by a backend when it cannot return results."""


# --------------------------------------------------------------------------- Tavily
def tavily_search(query: str, api_key: str, k: int, timeout: float) -> list[dict]:
    if not api_key:
        raise SearchBackendError("TAVILY_API_KEY is not set")
    body = json.dumps({"query": query, "max_results": k}).encode()
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
    except Exception as exc:  # network / HTTP / JSON errors
        raise SearchBackendError(f"Tavily request failed: {type(exc).__name__}") from exc
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", ""), "score": r.get("score", 0)}
        for r in data.get("results", [])[:k]
    ]


# --------------------------------------------------------------------------- Wikipedia
def _get_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def wikipedia_search(query: str, k: int, timeout: float) -> list[dict]:
    """Search Wikipedia, then fetch plain-text intro extracts for the top hits."""
    api = "https://en.wikipedia.org/w/api.php"
    try:
        params = urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": query, "srlimit": k, "format": "json"}
        )
        hits = _get_json(f"{api}?{params}", timeout).get("query", {}).get("search", [])
        if not hits:
            return []
        titles = [h["title"] for h in hits]
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exsentences": 5,
                "titles": "|".join(titles),
                "format": "json",
            }
        )
        pages = _get_json(f"{api}?{params}", timeout).get("query", {}).get("pages", {})
    except Exception as exc:
        raise SearchBackendError(f"Wikipedia request failed: {type(exc).__name__}") from exc

    extracts = {p.get("title"): p.get("extract", "") for p in pages.values()}
    results = []
    for h in hits:
        title = h["title"]
        # Fall back to the (HTML) search snippet if no extract came back.
        snippet = extracts.get(title) or html.unescape(re.sub(r"<[^>]+>", "", h.get("snippet", "")))
        results.append(
            {
                "title": f"Wikipedia: {title}",
                "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                "snippet": " ".join(snippet.split()),
                "score": 0,
            }
        )
    return results


# --------------------------------------------------------------------------- Simulated
@lru_cache(maxsize=2)
def _simulated_index(path: str) -> BM25Index:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    return BM25Index([Doc(title=e["title"], url=e["url"], text=e["snippet"]) for e in entries])


def simulated_search(query: str, corpus_path: Path, k: int) -> list[dict]:
    """Offline 'web search simulation' over a small curated corpus."""
    return [
        {"title": f"[Simulated web] {d.title}", "url": d.url, "snippet": d.text, "score": round(s, 3)}
        for d, s in _simulated_index(str(corpus_path)).search(query, k=k)
    ]


# --------------------------------------------------------------------------- Orchestration
def backend_chain(preferred: str, has_tavily_key: bool) -> list[str]:
    """Return the ordered list of backends to try."""
    if preferred == "tavily":
        return ["tavily", "simulated"]
    if preferred == "wikipedia":
        return ["wikipedia", "simulated"]
    if preferred == "simulated":
        return ["simulated"]
    # auto
    return (["tavily"] if has_tavily_key else []) + ["wikipedia", "simulated"]


def run_web_search(query: str, *, preferred: str, tavily_key: str, corpus_path: Path, k: int, timeout: float) -> dict:
    """Try each backend in turn; return results plus any fallback warnings."""
    warnings: list[str] = []
    for backend in backend_chain(preferred, bool(tavily_key)):
        try:
            if backend == "tavily":
                results = tavily_search(query, tavily_key, k, timeout)
            elif backend == "wikipedia":
                results = wikipedia_search(query, k, timeout)
            else:
                results = simulated_search(query, corpus_path, k)
            return {"backend": backend, "results": results, "warnings": warnings}
        except SearchBackendError as exc:
            warnings.append(f"{backend} unavailable ({exc}); fell back to next backend")
    # Only reachable if every backend raised (simulated never does unless the file is missing).
    raise SearchBackendError("All web search backends failed: " + "; ".join(warnings))
