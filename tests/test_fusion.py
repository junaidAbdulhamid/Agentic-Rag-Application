import copy

import pytest

from app.retrieval.fusion import reciprocal_rank_fusion


def chunk(chunk_id, **extra):
    base = {
        "chunk_id": chunk_id,
        "document_id": 1,
        "filename": "doc.pdf",
        "content": f"content {chunk_id}",
        "page_number": 1,
    }
    base.update(extra)
    return base


A, B, C, D = 1, 2, 3, 4


def semantic_list():
    return [
        chunk(A, similarity=0.9),
        chunk(B, similarity=0.8),
        chunk(C, similarity=0.7),
    ]


def keyword_list():
    return [
        chunk(B, keyword_score=0.5),
        chunk(D, keyword_score=0.4),
        chunk(A, keyword_score=0.3),
    ]


def ids(results):
    return [r["chunk_id"] for r in results]


def test_spec_example_ordering():
    fused = reciprocal_rank_fusion([semantic_list(), keyword_list()], k=60)
    assert ids(fused) == [B, A, D, C]


def test_score_math():
    fused = {r["chunk_id"]: r for r in reciprocal_rank_fusion(
        [semantic_list(), keyword_list()], k=60
    )}
    assert fused[A]["rrf_score"] == pytest.approx(1 / 61 + 1 / 63)
    assert fused[B]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[C]["rrf_score"] == pytest.approx(1 / 63)
    assert fused[D]["rrf_score"] == pytest.approx(1 / 62)


def test_custom_k_changes_scores():
    fused = reciprocal_rank_fusion([[chunk(A)]], k=1)
    assert fused[0]["rrf_score"] == pytest.approx(1 / 2)


def test_cross_list_deduplication():
    fused = reciprocal_rank_fusion([semantic_list(), keyword_list()])
    assert len(fused) == len(set(ids(fused))) == 4


def test_duplicate_within_one_list_counts_once_at_best_rank():
    dup_list = [chunk(A), chunk(B), chunk(A)]
    fused = {r["chunk_id"]: r for r in reciprocal_rank_fusion([dup_list])}
    assert fused[A]["rrf_score"] == pytest.approx(1 / 61)
    # B keeps its true position (rank 2) — the duplicate does not shift it.
    assert fused[B]["rrf_score"] == pytest.approx(1 / 62)


def test_metadata_and_scores_preserved_and_merged():
    fused = {r["chunk_id"]: r for r in reciprocal_rank_fusion(
        [semantic_list(), keyword_list()]
    )}
    # In both lists: both scores present
    assert fused[A]["similarity"] == 0.9
    assert fused[A]["keyword_score"] == 0.3
    # Semantic-only and keyword-only: the missing score is None
    assert fused[C]["similarity"] == 0.7
    assert fused[C]["keyword_score"] is None
    assert fused[D]["similarity"] is None
    assert fused[D]["keyword_score"] == 0.4
    for key in ("document_id", "filename", "content", "page_number"):
        assert key in fused[D]


def test_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_one_empty_list():
    fused = reciprocal_rank_fusion([[], keyword_list()])
    assert ids(fused) == [B, D, A]


def test_deterministic_tie_breaking():
    # X ranks 1st in list one, Y ranks 1st in list two: identical scores.
    # Tie-break by best rank (equal), then chunk_id ascending.
    list_one = [chunk(9), chunk(5)]
    list_two = [chunk(5), chunk(9)]
    first = reciprocal_rank_fusion([list_one, list_two])
    second = reciprocal_rank_fusion([list_two, list_one])
    assert ids(first) == ids(second) == [5, 9]


def test_equal_scores_ordered_by_chunk_id():
    # 7 and 3 both rank 1st in their own list (equal scores) -> chunk_id
    # ascending; 8 only ranks 2nd -> lower score, last.
    fused = reciprocal_rank_fusion([[chunk(7), chunk(8)], [chunk(3)]])
    assert ids(fused) == [3, 7, 8]


def test_top_k_truncation():
    fused = reciprocal_rank_fusion([semantic_list(), keyword_list()], top_k=2)
    assert ids(fused) == [B, A]


def test_inputs_not_mutated():
    sem, kw = semantic_list(), keyword_list()
    sem_before, kw_before = copy.deepcopy(sem), copy.deepcopy(kw)
    fused = reciprocal_rank_fusion([sem, kw])
    assert sem == sem_before and kw == kw_before
    # Returned dicts are new objects
    assert all(f is not original for f in fused for original in sem + kw)


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": -1}, {"top_k": 0}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[chunk(A)]], **kwargs)
