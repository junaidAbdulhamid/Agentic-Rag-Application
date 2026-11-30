# Agentic-Rag-Application
Full stack production level Agetnic rag application, lang graph for orchestration, fast api, postgreSQL, etc.

## Retrieval architecture (Module 2.1: hybrid search + reranking)

```
POST /query  {"question": ...}
      │
      ▼
run_rag_pipeline()                         app/generation/pipeline.py
      │
      ▼
hybrid_search(query, db)                   app/retrieval/hybrid_search.py
      │
      ├── 1. retrieve_documents()          app/retrieval/vector_search.py
      │      pgvector cosine distance      → SEMANTIC_TOP_K (20)   [similarity]
      │
      ├── 2. keyword_search()              app/retrieval/keyword_search.py
      │      Postgres FTS, ts_rank_cd      → KEYWORD_TOP_K (20)    [keyword_score]
      │
      ├── 3. reciprocal_rank_fusion()      app/retrieval/fusion.py
      │      Σ 1/(RRF_K + rank), dedup     → FUSION_TOP_K (15)     [rrf_score]
      │
      └── 4. rerank_documents()            app/retrieval/reranker.py
             local cross-encoder           → RERANK_TOP_K (5)      [rerank_score]
      │
      ▼
context "[Source n] ..." → LangChain prompt → OpenAI LLM → answer + sources
```

Semantic and keyword search run sequentially because they share one SQLAlchemy session.
`retrieve_documents()` is still available on its own as the semantic-only baseline for evaluations.

### Settings (`.env`, see `.env.example`)

| Setting | Default | Purpose |
|---|---|---|
| `SEMANTIC_TOP_K` | 20 | pgvector candidates |
| `KEYWORD_TOP_K` | 20 | full-text candidates |
| `FUSION_TOP_K` | 15 | candidates kept after RRF |
| `RERANK_TOP_K` | 5 | chunks sent to the LLM |
| `RRF_K` | 60 | RRF smoothing constant |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L6-v2` | local reranker |
| `RERANKER_BATCH_SIZE` | 16 | inference batch size |
| `RERANKER_MAX_LENGTH` | 512 | max tokens per (question, chunk) pair |

All of these must be positive integers. Startup fails otherwise.

### Notes

- **First query is slow.** The reranker loads lazily. The first request downloads the model weights (~90 MB, cached under `~/.cache/huggingface`) and loads torch, which takes roughly 10–30 s. After that, reranking 15 candidates takes about 50 ms on an Apple-silicon CPU.
- **Scores are ranking signals, not confidence.** `similarity` is 1 − cosine distance. `keyword_score` is PostgreSQL's `ts_rank_cd` cover-density rank, which is not BM25. `rrf_score` is a rank-fusion sum. `rerank_score` is an uncalibrated cross-encoder logit. None of these are probabilities. `similarity` or `keyword_score` is `null` when only one retriever found the chunk.
- Hybrid retrieval has not been evaluated against the semantic baseline yet. Don't assume it's better without measuring.

## Local setup

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.9+
pip install -r requirements.txt
cp .env.example .env                                   # then fill in values

docker compose up -d                                   # Postgres 16 + pgvector
python scripts/init_db.py                              # create tables
python -m scripts.create_indexes                       # HNSW + GIN indexes (idempotent)

uvicorn app.main:app --reload
```

```bash
curl -F "file=@paper.pdf" http://localhost:8000/documents/upload

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is knowledge distillation?"}'
```

## Tests

```bash
pytest -v
```

- Unit tests (`test_fusion`, `test_reranker`, `test_hybrid_search`, `test_api_query`) mock OpenAI and the cross-encoder. They make no paid calls and download no models.
- `test_keyword_search` runs against real PostgreSQL in a separate `ragdb_test` database, which it creates automatically. It never touches `ragdb`. Set `TEST_DATABASE_URL` to use a different database. If PostgreSQL is unreachable, the module is skipped and the reason is printed.
