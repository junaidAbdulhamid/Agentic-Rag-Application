"""Reciprocal Rank Fusion (Cormack et al., 2009).

Pure function: no database, embedding model, or LLM dependencies.

    RRF(chunk) = sum over result lists of 1 / (k + rank)

where rank starts at 1. RRF uses only rank positions, so it can combine
lists whose raw scores live on incomparable scales (cosine similarity vs.
ts_rank_cd).
"""

from typing import Any, Dict, List, Sequence

# Per-retriever score fields carried through fusion when present.
SCORE_FIELDS = ("similarity", "keyword_score")


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[Dict[str, Any]]],
    k: int = 60,
    top_k: int = 15
) -> List[Dict[str, Any]]:

    if k <= 0:
        raise ValueError("k must be positive.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    fused: Dict[Any, Dict[str, Any]] = {}
    best_rank: Dict[Any, int] = {}

    for results in result_lists:

        # A chunk repeated within one list only counts at its first
        # (best) position, so duplicates cannot inflate the score.
        seen_in_list = set()

        for rank, document in enumerate(results, start=1):

            chunk_id = document["chunk_id"]

            if chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)

            contribution = 1.0 / (k + rank)

            if chunk_id not in fused:
                # Shallow copy: never mutate the caller's dictionaries.
                entry = dict(document)
                for field in SCORE_FIELDS:
                    entry.setdefault(field, None)
                entry["rrf_score"] = 0.0
                fused[chunk_id] = entry
                best_rank[chunk_id] = rank
            else:
                entry = fused[chunk_id]
                best_rank[chunk_id] = min(best_rank[chunk_id], rank)
                # Fill in metadata/scores that earlier lists lacked.
                for key, value in document.items():
                    if entry.get(key) is None and value is not None:
                        entry[key] = value

            entry["rrf_score"] += contribution

    # Deterministic order: score desc, then best single-list rank,
    # then chunk_id.
    ranked = sorted(
        fused.values(),
        key=lambda d: (
            -d["rrf_score"],
            best_rank[d["chunk_id"]],
            d["chunk_id"]
        )
    )

    return ranked[:top_k]
