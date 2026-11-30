import copy
import sys
import types

import pytest

from app.retrieval import reranker
from app.retrieval.reranker import get_reranker, rerank_documents


class FakeCrossEncoder:
    """Stands in for sentence_transformers.CrossEncoder (no weights)."""

    def __init__(self, scores_by_content=None, fixed_scores=None):
        self.scores_by_content = scores_by_content or {}
        self.fixed_scores = fixed_scores
        self.calls = []

    def predict(self, pairs, batch_size=32, show_progress_bar=None):
        self.calls.append({"pairs": list(pairs), "batch_size": batch_size})
        if self.fixed_scores is not None:
            return self.fixed_scores
        return [self.scores_by_content[content] for _, content in pairs]


def doc(chunk_id, content, rrf_score=0.01, **extra):
    base = {
        "chunk_id": chunk_id,
        "document_id": 10,
        "filename": "doc.pdf",
        "page_number": 2,
        "content": content,
        "similarity": 0.5,
        "keyword_score": None,
        "rrf_score": rrf_score,
    }
    base.update(extra)
    return base


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeCrossEncoder(scores_by_content={"a": 1.0, "b": 9.0, "c": -3.0})
    monkeypatch.setattr(reranker, "get_reranker", lambda: model)
    return model


@pytest.fixture
def candidates():
    return [doc(1, "a"), doc(2, "b"), doc(3, "c")]


def test_pair_construction_and_batch_size(fake_model, candidates):
    rerank_documents("what is x?", candidates, top_k=3)
    call = fake_model.calls[0]
    assert call["pairs"] == [("what is x?", "a"), ("what is x?", "b"),
                             ("what is x?", "c")]
    assert call["batch_size"] == 16


def test_descending_order_and_scores_attached(fake_model, candidates):
    result = rerank_documents("q", candidates, top_k=3)
    assert [r["chunk_id"] for r in result] == [2, 1, 3]
    assert [r["rerank_score"] for r in result] == [9.0, 1.0, -3.0]


def test_top_k_truncation(fake_model, candidates):
    result = rerank_documents("q", candidates, top_k=2)
    assert [r["chunk_id"] for r in result] == [2, 1]


def test_empty_input_does_not_load_model(monkeypatch):
    def fail():
        raise AssertionError("model must not be loaded for empty input")
    monkeypatch.setattr(reranker, "get_reranker", fail)
    assert rerank_documents("q", [], top_k=5) == []


def test_metadata_preserved(fake_model, candidates):
    result = rerank_documents("q", candidates, top_k=1)[0]
    expected = {**candidates[1], "rerank_score": 9.0}
    assert result == expected


def test_score_count_mismatch_raises(monkeypatch, candidates):
    model = FakeCrossEncoder(fixed_scores=[1.0, 2.0])
    monkeypatch.setattr(reranker, "get_reranker", lambda: model)
    with pytest.raises(RuntimeError, match="2 scores for 3 candidates"):
        rerank_documents("q", candidates, top_k=3)


def test_tie_break_by_rrf_then_chunk_id(monkeypatch):
    model = FakeCrossEncoder(fixed_scores=[5.0, 5.0, 5.0])
    monkeypatch.setattr(reranker, "get_reranker", lambda: model)
    docs = [doc(30, "x", rrf_score=0.01), doc(20, "y", rrf_score=0.02),
            doc(10, "z", rrf_score=0.01)]
    result = rerank_documents("q", docs, top_k=3)
    assert [r["chunk_id"] for r in result] == [20, 10, 30]


def test_inputs_not_mutated(fake_model, candidates):
    before = copy.deepcopy(candidates)
    result = rerank_documents("q", candidates, top_k=3)
    assert candidates == before
    assert all("rerank_score" not in c for c in candidates)
    assert all(r is not c for r in result for c in candidates)


def test_invalid_top_k(fake_model, candidates):
    with pytest.raises(ValueError):
        rerank_documents("q", candidates, top_k=0)


def test_model_is_loaded_once_and_reused(monkeypatch):
    constructed = []

    class RecordingCrossEncoder:
        def __init__(self, name, max_length=None):
            constructed.append((name, max_length))

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.CrossEncoder = RecordingCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    get_reranker.cache_clear()
    try:
        first = get_reranker()
        second = get_reranker()
        assert first is second
        assert constructed == [("cross-encoder/ms-marco-MiniLM-L6-v2", 512)]
    finally:
        get_reranker.cache_clear()


def test_importing_module_does_not_import_sentence_transformers():
    import subprocess

    code = (
        "import sys; import app.retrieval.reranker; "
        "sys.exit(1 if 'sentence_transformers' in sys.modules else 0)"
    )
    # Fresh interpreter so other tests' imports do not interfere.
    completed = subprocess.run([sys.executable, "-c", code])
    assert completed.returncode == 0
