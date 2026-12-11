"""Small deterministic retrieval metrics for offline RAG evaluation datasets."""

from collections.abc import Iterable, Sequence
from math import log2
from typing import Any


def _relevant_ids(relevant: Iterable[str] | dict[str, float]) -> dict[str, float]:
    if isinstance(relevant, dict):
        return {str(key): float(value) for key, value in relevant.items() if float(value) > 0}
    return {str(key): 1.0 for key in relevant}


def retrieval_metrics(ranked_ids: Sequence[str], relevant: Iterable[str] | dict[str, float],
                     k: int = 5) -> dict[str, float]:
    """Compute Recall@K, Precision@K, MRR, and NDCG@K for one query.

    `relevant` may map document IDs to graded relevance (for NDCG). Duplicate
    retrievals count once, and missing result slots still count in Precision@K.
    """
    if k < 1:
        raise ValueError("k must be positive")
    grades = _relevant_ids(relevant)
    unique_ranked = list(dict.fromkeys(str(item) for item in ranked_ids))
    top = unique_ranked[:k]
    relevant_count = len(grades)
    hits = [item for item in top if item in grades]
    reciprocal_rank = next((1.0 / rank for rank, item in enumerate(unique_ranked, 1)
                            if item in grades), 0.0)
    dcg = sum(grades[item] / log2(rank + 1) for rank, item in enumerate(top, 1) if item in grades)
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(grade / log2(rank + 1) for rank, grade in enumerate(ideal, 1))
    return {
        f"recall@{k}": len(hits) / relevant_count if relevant_count else 0.0,
        f"precision@{k}": len(hits) / k,
        "mrr": reciprocal_rank,
        f"ndcg@{k}": dcg / idcg if idcg else 0.0,
    }


def mean_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Macro-average per-query metrics; empty datasets produce zero scores."""
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(float(row.get(key, 0.0)) for row in rows) / len(rows) for key in keys}


def citation_accuracy(cited_references: Sequence[str], allowed_references: Iterable[str]) -> float:
    """Return the share of emitted citation labels that resolve to supplied sources."""
    cited = list(cited_references)
    if not cited:
        return 1.0
    allowed = {str(reference) for reference in allowed_references}
    return sum(reference in allowed for reference in cited) / len(cited)
