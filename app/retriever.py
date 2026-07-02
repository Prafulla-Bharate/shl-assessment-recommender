from __future__ import annotations

from typing import List, Tuple

from app.catalog import VectorIndex
from app.schemas import CatalogItem, Recommendation


def retrieve(index: VectorIndex, query: str, k: int) -> List[Tuple[CatalogItem, float]]:
    return index.search(query, k=k)


def to_recommendations(hits: List[Tuple[CatalogItem, float]], limit: int = 10) -> List[Recommendation]:
    limit = max(1, min(limit, 10))
    return [
        Recommendation(name=item.name, url=item.url, test_type=item.test_type)
        for item, _score in hits[:limit]
    ]


def format_context(hits: List[Tuple[CatalogItem, float]]) -> str:
    """Render retrieved catalog items as grounding context for the LLM.
    This is the only source of truth the model is allowed to draw on for
    names, URLs, and facts about assessments."""
    blocks = []
    for item, score in hits:
        blocks.append(
            f"- name: {item.name}\n"
            f"  url: {item.url}\n"
            f"  test_type: {item.test_type}\n"
            f"  duration_minutes: {item.duration_minutes}\n"
            f"  job_levels: {', '.join(item.job_levels)}\n"
            f"  remote_testing: {item.remote_testing}\n"
            f"  adaptive_irt: {item.adaptive_irt}\n"
            f"  description: {item.description}\n"
            f"  relevance_score: {score:.3f}"
        )
    return "\n".join(blocks) if blocks else "(no catalog matches found)"
