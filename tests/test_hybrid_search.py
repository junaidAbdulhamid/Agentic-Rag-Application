from types import SimpleNamespace

import pytest

from app.retrieval import hybrid_search as hs
from app.retrieval.fusion import reciprocal_rank_fusion

SETTINGS = SimpleNamespace(
    SEMANTIC_TOP_K=7,
    KEYWORD_TOP_K=6,
    FUSION_TOP_K=4,
    RERANK_TOP_K=2,
    RRF_K=10,
)


def item(chunk_id, **scores):
    return {"chunk_id": chunk_id, "document_id": 1, "filename": "f.pdf",
            "content": f"c{chunk_id}", "page_number": 1, **scores}


class Recorder:
    """Records stage calls and returns canned results."""

    def __init__(self, semantic, keyword, real_fusion=True):
        self.calls = []
        self.semantic = semantic
        self.keyword = keyword
        self.real_fusion = real_fusion

    def install(self, monkeypatch):
        monkeypatch.setattr(hs, "get_settings", lambda: SETTINGS)
        monkeypatch.setattr(hs, "retrieve_documents", self.retrieve)
        monkeypatch.setattr(hs, "keyword_search", self.keyword_search)
        monkeypatch.setattr(hs, "reciprocal_rank_fusion", self.fuse)
        monkeypatch.setattr(hs, "rerank_documents", self.rerank)
        return self

    def retrieve(self, query, db, top_k):
        self.calls.append(("semantic", query, db, top_k))
        return self.semantic

    def keyword_search(self, query, db, top_k):
        self.calls.append(("keyword", query, db, top_k))
        return self.keyword

    def fuse(self, result_lists, k, top_k):
        self.calls.append(("fusion", result_lists, k, top_k))
        self.fused = reciprocal_rank_fusion(result_lists, k=k, top_k=top_k)
        return self.fused

    def rerank(self, query, documents, top_k):
        self.calls.append(("rerank", query, documents, top_k))
        # Reverse order to prove hybrid_search returns the reranker output.
        out = [{**d, "rerank_score": float(i)}
               for i, d in enumerate(reversed(documents))]
        return out[:top_k]


DB = object()


def test_stage_order_config_and_data_flow(monkeypatch):
    semantic = [item(1, similarity=0.9), item(2, similarity=0.8)]
    keyword = [item(2, keyword_score=0.4), item(3, keyword_score=0.2)]
    rec = Recorder(semantic, keyword).install(monkeypatch)

    result = hs.hybrid_search("question", DB)

    assert [c[0] for c in rec.calls] == ["semantic", "keyword", "fusion",
                                         "rerank"]
    assert rec.calls[0] == ("semantic", "question", DB, 7)
    assert rec.calls[1] == ("keyword", "question", DB, 6)
    assert rec.calls[2][1] == [semantic, keyword]
    assert rec.calls[2][2:] == (10, 4)
    assert rec.calls[3][1] == "question"
    assert rec.calls[3][2] is rec.fused
    assert rec.calls[3][3] == 2
    assert len(result) == 2
    assert all("rerank_score" in r and "rrf_score" in r for r in result)


def test_semantic_only_results(monkeypatch):
    rec = Recorder([item(1, similarity=0.9)], []).install(monkeypatch)
    result = hs.hybrid_search("q", DB)
    assert [r["chunk_id"] for r in result] == [1]
    assert result[0]["similarity"] == 0.9
    assert result[0]["keyword_score"] is None
    assert rec.calls[-1][0] == "rerank"


def test_keyword_only_results(monkeypatch):
    Recorder([], [item(5, keyword_score=0.3)]).install(monkeypatch)
    result = hs.hybrid_search("q", DB)
    assert [r["chunk_id"] for r in result] == [5]
    assert result[0]["similarity"] is None
    assert result[0]["keyword_score"] == 0.3


def test_empty_results_skip_reranker(monkeypatch):
    rec = Recorder([], []).install(monkeypatch)
    assert hs.hybrid_search("q", DB) == []
    assert "rerank" not in [c[0] for c in rec.calls]


@pytest.mark.parametrize("failing_stage", ["retrieve_documents",
                                           "keyword_search",
                                           "reciprocal_rank_fusion",
                                           "rerank_documents"])
def test_failures_propagate(monkeypatch, failing_stage):
    Recorder([item(1)], [item(1)]).install(monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError(f"{failing_stage} failed")

    monkeypatch.setattr(hs, failing_stage, boom)
    with pytest.raises(RuntimeError, match=failing_stage):
        hs.hybrid_search("q", DB)


def test_logs_do_not_contain_query_text(monkeypatch, caplog):
    Recorder([item(1)], []).install(monkeypatch)
    secret_question = "my-private-question-text"
    with caplog.at_level("INFO", logger=hs.__name__):
        hs.hybrid_search(secret_question, DB)
    assert caplog.records, "expected a summary log line"
    assert all(secret_question not in r.getMessage() for r in caplog.records)
    assert "final=1" in caplog.records[-1].getMessage()
