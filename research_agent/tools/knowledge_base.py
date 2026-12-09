"""Document-retrieval tool backend: BM25 search over local Markdown documents.

Each Markdown file is split into its `## ` sections so results are focused passages
rather than whole documents. Every passage keeps a stable `kb://file.md#section` URL
that the agent uses as a citable source.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from ..text import BM25Index, Doc


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_markdown_sections(directory: Path) -> list[Doc]:
    """Split every *.md file in `directory` into one Doc per `## ` section."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {directory}")
    docs: list[Doc] = []
    for path in sorted(directory.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title_match = re.search(r"^# (.+)$", raw, flags=re.MULTILINE)
        doc_title = title_match.group(1).strip() if title_match else path.stem
        # re.split with a capture group returns [preamble, heading1, body1, heading2, body2, ...]
        parts = re.split(r"^## (.+)$", raw, flags=re.MULTILINE)
        for heading, body in zip(parts[1::2], parts[2::2]):
            text = " ".join(body.split())
            if text:
                docs.append(
                    Doc(
                        title=f"{doc_title} — {heading.strip()}",
                        url=f"kb://{path.name}#{_slug(heading)}",
                        text=text,
                    )
                )
    return docs


@lru_cache(maxsize=4)
def get_index(directory: str) -> BM25Index:
    """Build (once) and cache the BM25 index for a directory."""
    return BM25Index(load_markdown_sections(Path(directory)))


def search_knowledge_base(query: str, directory: Path, k: int = 3) -> list[dict]:
    index = get_index(str(directory))
    return [
        {"title": d.title, "url": d.url, "snippet": d.text, "score": round(score, 3)}
        for d, score in index.search(query, k=k)
    ]
