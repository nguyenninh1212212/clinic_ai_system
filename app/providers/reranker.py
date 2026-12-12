import os
import re
from pathlib import Path

import structlog

from app.core.config import get_settings

logger = structlog.get_logger(__name__)


class HybridReranker:
    """Rerank fused retrieval candidates lexically or with an optional cross-encoder."""

    def __init__(self) -> None:
        self._model = None
        self._model_name = ""
        self._warned_model = ""

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        model_name = get_settings().reranker_model.strip()
        if model_name:
            try:
                settings = get_settings()
                os.environ.setdefault("HF_HOME", str(Path(settings.hf_home).resolve()))
                from sentence_transformers import CrossEncoder
                if self._model is None or self._model_name != model_name:
                    self._model = CrossEncoder(model_name)
                    self._model_name = model_name
                pairs = [(query, item.get("text", "")) for item in candidates]
                scores = self._model.predict(
                    pairs,
                    batch_size=16,
                    show_progress_bar=False,
                )
                ranked = [{**item, "score": float(score)} for item, score in zip(candidates, scores)]
                return sorted(ranked, key=lambda item: item["score"], reverse=True)[:top_k]
            except Exception as exc:
                self._model = None
                if self._warned_model != model_name:
                    logger.warning("reranker_unavailable_using_lexical_fallback", model=model_name,
                                   error_type=type(exc).__name__)
                    self._warned_model = model_name
        terms = set(re.findall(r"[\w-]{3,}", query.lower()))
        max_rrf = max((float(item.get("rrf_score", 0.0)) for item in candidates), default=0.0)
        ranked = []
        for item in candidates:
            text = item.get("text", "").lower()
            lexical = sum(term in text for term in terms) / max(1, len(terms))
            semantic = float(item.get("semantic_score", 0.0))
            if max_rrf:
                fusion = float(item.get("rrf_score", 0.0)) / max_rrf
                score = 0.65 * fusion + 0.20 * semantic + 0.15 * lexical
            else:
                score = 0.75 * semantic + 0.25 * lexical
            ranked.append({**item, "score": round(score, 4)})
        return sorted(ranked, key=lambda item: item["score"], reverse=True)[:top_k]


reranker = HybridReranker()
