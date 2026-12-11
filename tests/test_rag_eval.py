import pytest

from app.modules.rag_eval import citation_accuracy, mean_metrics, retrieval_metrics


def test_retrieval_metrics_with_graded_relevance_and_duplicate_results():
    result = retrieval_metrics(["irrelevant", "a", "a", "b"], {"a": 3, "b": 1}, k=3)
    assert result["recall@3"] == 1.0
    assert result["precision@3"] == pytest.approx(2 / 3)
    assert result["mrr"] == 0.5
    assert 0 < result["ndcg@3"] < 1


def test_retrieval_metrics_handles_empty_gold_set_and_invalid_k():
    assert retrieval_metrics(["a"], [], k=2) == {
        "recall@2": 0.0, "precision@2": 0.0, "mrr": 0.0, "ndcg@2": 0.0,
    }
    with pytest.raises(ValueError):
        retrieval_metrics([], [], k=0)


def test_mean_metrics_macro_averages_rows():
    assert mean_metrics([{"mrr": 1.0}, {"mrr": 0.0}]) == {"mrr": 0.5}
    assert mean_metrics([]) == {}


def test_citation_accuracy_uses_only_resolvable_labels():
    assert citation_accuracy(["R1", "K1", "R9"], {"R1", "K1"}) == pytest.approx(2 / 3)
    assert citation_accuracy([], set()) == 1.0
