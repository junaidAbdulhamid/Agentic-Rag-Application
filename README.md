# Agentic-Rag-Application
Full stack production level Agetnic rag application, lang graph for orchestration, fast api, postgreSQL, etc.

## Query orchestration (Module 2.2: LangGraph agentic RAG)

`POST /query` runs a LangGraph workflow by default (`RAG_MODE=agentic`):

```
POST /query → validate → run_agentic_rag()            app/agents/graph.py
   │   initial_state(question)  +  context=AgentContext(db, run_id)
   ▼
 START → retrieve ──► evaluate ──┬─ sufficient=True ─► generate ─► END
         │            │          └─ otherwise ───────► abstain ──► END
         │            │
         │            └─ CONTEXT_EVALUATION_PROMPT | llm.with_structured_output(ContextEvaluation)
         │               (skipped when retrieval returns nothing)
         └─ hybrid_search() (Module 2.1)
   ▼
 {answer, sources}   (generate: LLM answer + sources · abstain: fixed message + [])
```

| Node | Reads | Returns (partial state update) |
|---|---|---|
| `retrieve` | `question` + `runtime.context.db` | `retrieved_documents` |
| `evaluate` | `question`, `retrieved_documents` | `context_sufficient`, `evaluation_reason` |
| `generate` | `question`, `retrieved_documents` | `answer`, `sources` |
| `abstain` | `retrieved_documents` | `answer` (fixed), `sources=[]` |

- The graph is compiled once per process. The request's DB session is passed per call through LangGraph's runtime context and is never stored in graph state.
- **Abstention vs. failure:** insufficient context, or no documents at all, returns HTTP 200 with *"The available documents do not contain sufficient information to answer your question."* Evaluator or OpenAI errors and malformed structured output return HTTP 500. They are never disguised as abstentions.
- `RAG_MODE=baseline` runs the original deterministic pipeline (`run_rag_pipeline`) for comparisons. `EVALUATOR_MODEL` defaults to `LLM_MODEL`.
- Each request makes one extra LLM call (the evaluator, ~1–2 s) whenever documents are retrieved. The evaluator can be wrong in both directions. Structured output guarantees the response *shape*, not that the judgment is correct.

### Manual test (Swagger UI: http://localhost:8000/docs)

1. `POST /documents/upload` with a PDF that covers knowledge distillation.
2. `POST /query` with `{"question": "What is knowledge distillation?"}`. Expect an answer with `[Source n]` citations and a populated `sources` list.
3. `POST /query` with `{"question": "What were Apple's quarterly earnings?"}`. Expect the abstention message and `"sources": []`.
4. The empty-database and failure paths are covered by `tests/test_agent_api.py` (mocked, plus the isolated `ragdb_test` database), so your documents are never deleted.

Server logs show the path each request took, e.g. `agent run_id=1a2b3c4d node=evaluate sufficient=False`, then `node=abstain cause=evaluator_insufficient`, then `finished outcome=abstained`. Question text and document content are never logged.

## Retrieval architecture (Module 2.1: hybrid search + reranking)

```
retrieve node (agentic) / run_rag_pipeline() (baseline)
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

- Unit tests (`test_fusion`, `test_reranker`, `test_hybrid_search`, `test_api_query`, `test_agent_nodes`, `test_agent_graph`, `test_agent_api`) mock OpenAI and the cross-encoder. They make no paid calls and download no models.
- `test_agent_graph` executes the real compiled LangGraph workflow with only node-internal calls faked.
- `test_keyword_search` and the upload test in `test_agent_api` run against real PostgreSQL in a separate `ragdb_test` database, which it creates automatically. It never touches `ragdb`. Set `TEST_DATABASE_URL` to use a different database. If PostgreSQL is unreachable, the module is skipped and the reason is printed.
