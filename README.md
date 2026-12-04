# Agentic-Rag-Application
Full stack production level Agetnic rag application, lang graph for orchestration, fast api, postgreSQL, etc.

## Query orchestration (Modules 2.2–2.3: self-correcting agentic RAG)

`POST /query` runs a LangGraph workflow by default (`RAG_MODE=agentic`):

```
POST /query → validate → run_agentic_rag()                    app/agents/graph.py
   │  initial_state(question) + context=AgentContext(db, run_id) + recursion_limit
   ▼
 START → retrieve ◄──────────────────────┐  hybrid_search(search_query)
           │                             │
         evaluate                        │  LLM: is the context sufficient for the
           │                             │  ORIGINAL question? (skipped if 0 docs)
           ├─ sufficient ─► generate     │  existing LCEL chain, original question
           │                  │          │
           │               validate      │  1. structural [Source N] check (regex)
           │                  │          │  2. LLM grounding check (only if 1 passes)
           │        valid ─► END         │
           │      invalid ─► abstain     │
           ├─ docs found & retries left ─► rewrite ─┘  LLM: new search_query
           │                                │
           │                                └─ duplicate/empty ─► abstain
           └─ otherwise ───────────────────────────────────────► abstain ─► END
```

| Node | Reads | Returns (partial state update) |
|---|---|---|
| `retrieve` | `search_query`, `previous_queries` + `runtime.context.db` | `retrieved_documents` (replaced), `previous_queries` (+1), evaluation reset |
| `evaluate` | `question`, `retrieved_documents` | `context_sufficient`, `evaluation_reason` |
| `rewrite` | `question`, `search_query`, `evaluation_reason`, `previous_queries`, `retry_count` | new `search_query` + `retry_count + 1`, **or** `rewrite_exhausted=True` |
| `generate` | `question`, `retrieved_documents` | candidate `answer`, all candidate `sources` |
| `validate` | `answer`, `sources`, `question`, `retrieved_documents` | `citations_valid`, `citation_errors`, cited-only `sources` (original ids) |
| `abstain` | diagnostics | fixed `answer`, `sources=[]` |

**Retry budget.** `MAX_RETRIEVAL_RETRIES` (default 2, range 0–5) is the number of extra retrievals, so a request makes at most R + 1. `retry_count` goes up only when a rewrite is accepted and scheduled. A rewrite that is empty, or that matches an earlier query once case and whitespace are ignored (`normalize_query`), ends the loop. Nothing is rewritten when retrieval returns zero documents, because that only happens when the corpus is empty. LangGraph's `recursion_limit` (3R + 10, above the longest valid path of 3R + 5 steps) is a backstop. Hitting it returns HTTP 500.

**Same chunks on a retry.** If a rewritten query brings back exactly the same chunks as the previous attempt (order ignored), the evaluator is not called again. The earlier "insufficient" verdict stands, and the rewriter is told to try a substantially different query. This saves LLM calls and stops a second judgment of the same evidence from counting as a successful retry.

**Citations.** The only valid syntax is `[Source N]`, where N is a positive integer. Anything that looks like a citation but isn't exactly that (`[Source 1, 2]`, `[Sources 1-3]`, `[Source 0]`, `[Source one]`, `[Source]`, `[source 1]`, an unclosed `[Source 2`) rejects the whole answer. Ordinary bracketed text such as `[source code]` or `[Sources and Methods]` contains no number, so it isn't treated as a citation. So do ids that don't exist. Invalid markers are never stripped out to let the rest through. The LLM grounding check runs only after the structural check passes. It rejects unsupported, uncited, contradicted or numerically wrong claims, and treats any inconsistent result as a failure. On success, only the sources the answer cites are returned, with their original ids. Neither check guarantees the answer is factually correct.

**Outcomes (HTTP 200):**
- **Grounded answer:** the answer plus the sources it cites.
- **Insufficient evidence after retries:** *"The available documents do not contain sufficient information to answer your question."*
- **Generator abstained:** the model returned the `INSUFFICIENT_CONTEXT` token. Surrounding quotes, markdown, punctuation and letter case are tolerated (`is_no_answer`), but the token inside a longer answer is not. You get the same message as above, and baseline mode never shows the raw token either.
- **Answer failed validation:** *"I could not produce an answer that was adequately supported by the sources."*

A rejected answer is never returned. Infrastructure, OpenAI or malformed-output failures return HTTP 500 and are never disguised as abstentions.

**Request deadline.** `REQUEST_DEADLINE_SECONDS` (default 120) limits how long one agentic request can run. The deadline is checked before every retrieval or LLM step. Once it has passed, the request returns **HTTP 503** with `Retry-After`, and no further paid calls are made. A step that has already started can still run past the deadline, by at most one OpenAI call's own timeout (`OPENAI_TIMEOUT_SECONDS × (1 + OPENAI_MAX_RETRIES)`).

**LLM call budget, R = 2, success on the last attempt:** 3 evaluations + 2 rewrites + 1 generation + 1 grounding check = **7 calls**. This excludes embedding calls, provider retries, and the local reranker. The rewriter, evaluator and grounding check use `EVALUATOR_MODEL`, which defaults to `LLM_MODEL`.

**Design choices.**
- Each retrieval *replaces* the previous documents instead of adding to them. This keeps the prompts small and source ids stable, but evidence split across two attempts is never combined.
- A failed citation check abstains. There is no generation retry yet.
- `RAG_MODE=baseline` runs the deterministic pipeline (`run_rag_pipeline`). It doesn't use the retry loop.

### Manual test (Swagger UI: http://localhost:8000/docs)

```bash
docker compose up -d
python scripts/init_db.py && python -m scripts.create_indexes
python -m uvicorn app.main:app --reload
```

1. `POST /documents/upload` with a machine-learning PDF.
2. `{"question": "What is knowledge distillation?"}`. Expect a grounded answer that lists only the cited sources.
3. `{"question": "How do companies make massive AI models smaller?"}`. This may trigger a rewrite. Whether it does depends on your corpus, so watch the logs for `node=rewrite accepted=True`.
4. `{"question": "What were Apple's quarterly earnings?"}`. Expect up to R rewrites, then abstention.
5. Set `MAX_RETRIEVAL_RETRIES=0` and restart. Insufficient context should now abstain right away.
6. Invalid citations, unsupported claims, an empty database, and operational failures are covered by mocked tests (`tests/test_agent_graph.py`, `tests/test_agent_api.py`, `tests/test_retry_loop.py`). Your documents are never deleted.

Logs show the path each request took, e.g. `node=retrieve attempt=2`, `node=rewrite accepted=True retry=1 retries_remaining=1`, `node=validate structural_valid=True semantic_valid=True`, `finished outcome=answered retrievals=2`. Questions, queries, answers and document text are never logged.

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

## Production hardening

| Concern | Behaviour | Settings |
|---|---|---|
| Auth | `/query` and `/documents/upload` require an `X-API-Key` header when `API_KEY` is set (constant-time compare). `/`, `/health` and `/docs` stay public. With no key set, a warning is logged at startup. | `API_KEY` |
| Rate limits | Per-client sliding window. Over the limit you get 429 with `Retry-After`. In-memory and per process, keyed by client IP, so use a shared store (e.g. Redis) behind multiple replicas or a proxy. | `RATE_LIMIT_QUERY_PER_MINUTE`, `RATE_LIMIT_UPLOAD_PER_MINUTE` |
| Upload cost cap | Documents over the chunk limit are rejected with 422 *before* any embedding call | `MAX_CHUNKS_PER_DOCUMENT` |
| Duplicate uploads | Identical bytes (SHA-256) return the existing document with `"status": "duplicate"` and make no embedding calls. A unique index handles concurrent uploads. | — |
| OpenAI timeouts | Chat and embedding calls time out and retry within bounds | `OPENAI_TIMEOUT_SECONDS`, `OPENAI_MAX_RETRIES` |
| Bad input | A NUL byte in a question returns 422. NUL bytes in extracted PDF text or filenames are stripped. Corrupt PDFs return 422 "Unreadable PDF file." | — |
| Logging | App loggers write timestamped logs to stderr at `LOG_LEVEL`. Third-party libraries log at WARNING. | `LOG_LEVEL` |

```bash
curl -X POST http://localhost:8000/query -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" -d '{"question": "What is knowledge distillation?"}'
```

In Swagger UI, add the header in each request's **X-API-Key** field.

## Local setup

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.9+
pip install -r requirements.txt
cp .env.example .env                                   # then fill in values

docker compose up -d                                   # Postgres 16 + pgvector
python scripts/init_db.py                              # pgvector + tables + additive migrations (idempotent)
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

- Unit tests (`test_fusion`, `test_reranker`, `test_hybrid_search`, `test_api_query`, `test_agent_nodes`, `test_agent_graph`, `test_agent_api`, `test_query_rewriter`, `test_retry_loop`, `test_citation_validator`) mock OpenAI and the cross-encoder. They make no paid calls and download no models.
- `test_agent_graph` executes the real compiled LangGraph workflow with only node-internal calls faked.
- `test_keyword_search` and the upload test in `test_agent_api` run against real PostgreSQL in a separate `ragdb_test` database, which it creates automatically. It never touches `ragdb`. Set `TEST_DATABASE_URL` to use a different database. If PostgreSQL is unreachable, the module is skipped and the reason is printed.
- Evaluation tests (`test_eval_metrics`, `test_eval_adapters`, `test_eval_runner`) mock every OpenAI call and the database. `test_eval_runner::test_end_to_end_cli_evaluation` runs the CLI end to end through the real adapters, pipeline and compiled graph.

## Offline evaluation (Module 3.1)

This module benchmarks three architectures against one versioned golden dataset and one corpus.

| system | path | code reused |
|---|---|---|
| `vector` | pgvector top-`TOP_K` → generate | `execute_rag_pipeline(retriever=retrieve_documents)` |
| `hybrid` | semantic + FTS → RRF → rerank → generate | `execute_rag_pipeline()` (the production `RAG_MODE=baseline`) |
| `agentic` | hybrid → evaluate → rewrite/retry → generate → validate citations | `execute_agentic_rag(trace=True)` (the production graph) |

```
golden_dataset.json ──► datasets (schema, hashes, quotes on page, quotes in a chunk)
        │
        ▼                           ragdb_eval (isolated)
     runner ── per question × system ──► adapter.run(question only, fresh Session)
        │                                   │  EvaluationOutput: attempts, decisions,
        │                                   │  citation outcome, latency, usage
        ├─► retrieval_eval  (P/R/Hit@K, RR on initial / every attempt / final)
        ├─► answer_eval     (deterministic citations; which judges apply)
        ├─► judges          (optional, paid; separate usage + latency)
        └─► results.jsonl   (one line per unit, fsync'd)
                 │
            reporting ──► summary.json · comparison.csv · report.md
                          (overall, per slice, paired bootstrap CIs)
```

`app/evaluation/` is never imported by the API. Only three production changes were made:
- The `execute_*` functions return internal results. `run_rag_pipeline` and `run_agentic_rag` still return exactly `{answer, sources}`.
- `store_pages` was split out of ingestion.
- `create_chat_model` was added in `app/generation/llm.py`.

### Commands

```bash
python scripts/run_evaluation.py validate                 # free: schema, hashes, quotes, chunking
python scripts/run_evaluation.py run --limit 5            # free dry run: plan + worst-case LLM calls

# Paid (OpenAI). Each command needs --live:
python scripts/run_evaluation.py prepare-corpus --live    # embed the corpus once into ragdb_eval
python scripts/run_evaluation.py run --live --deterministic-only            # no judges
python scripts/run_evaluation.py run --live --pricing eval_data/pricing.example.json
python scripts/run_evaluation.py run --live --systems hybrid,agentic --slice multi_hop --limit 10
python scripts/run_evaluation.py run --live --resume eval_results/<run_id>  # finish an interrupted run
python scripts/run_evaluation.py report eval_results/<run_id>               # rebuild the reports
```

**Budget.** Before any work starts, the runner computes the worst-case number of LLM calls:
- vector and hybrid: 1 call per question;
- agentic: `2·MAX_RETRIEVAL_RETRIES + 3` calls per question;
- judges: 4 calls per question per system.

It refuses to run above `--max-llm-calls` (default 600). The full seed run, with judges, needs at most 420 calls.

**Database.** Runs use `EVAL_DATABASE_URL`. By default that is the database `ragdb_eval` on the same server. If it points at the application database, the runner refuses to run. It also refuses if the evaluation database contains documents that are not in the corpus. It never deletes anything.

### Metrics, and the population each one covers

- **Retrieval:** Precision@K, Recall@K, Hit@K and MRR, measured over annotated evidence spans.
  - A chunk is relevant if it contains a span's quote.
  - Precision@K always divides by K.
  - On unanswerable questions every retrieval metric is *undefined* and excluded, never 0.
  - For agentic runs, metrics are reported on the initial retrieval, on every attempt, and on the final retrieval.
- **Answer quality:** computed only on answers that were given.
  - LLM judges score correctness, faithfulness, relevance and citations from 1 to 5. A score of 4 or more counts as a pass.
  - Deterministic citation checks also run: structural validity and cited-evidence precision.
  - When a judge fails, it is recorded as `status=error` and counted as missing. It is never scored as 0.
- **Behaviour:**
  - Correct abstention is measured on unanswerable questions. False abstention is measured on answerable ones.
  - Task success is undetermined when correctness wasn't judged.
  - The operational error rate is reported separately.
- **Agent:**
  - Retry frequency.
  - *Internal* recovery: the evaluator decided the final context was sufficient.
  - *Ground-truth* recall change after a retry.
  - Citation rejection rate, split into structural and semantic.
  - Retry budget compliance.
- **Performance:**
  - Latency is p50/p95 of `adapter.run()`. The cross-encoder is loaded before timing starts. The first OpenAI connection is included in the timing.
  - LLM calls per question.
  - Tokens come only from provider usage metadata. Missing usage shows as unknown, not 0.
  - Cost is computed only with `--pricing`.
  - Embedding tokens are not reported by LangChain, so they are unknown.
  - Judge overhead is reported separately.
- **Comparisons:** paired per-question differences on shared questions, with a seeded 95% bootstrap CI.
  - With fewer than 10 pairs the result is labelled "insufficient sample".
  - Nothing is ever labelled statistically significant.

### Golden dataset

The seed corpus (`eval_data/documents/`) is fictional on purpose. The answers can only come from retrieval, not from what the model already knows. It contains:
- 4 documents, including a distractor and an embedded prompt-injection note;
- 20 reviewed examples across all six slices: direct, paraphrase, multi_hop, technical_keyword, no_answer and adversarial.

Each example has an `id`, a `question`, a `slice` and `answerable`. Answerable examples also have an `expected_answer` and one or more evidence spans. Unanswerable examples have `expected_answer` set to null and no evidence.

Each evidence span is `{doc_id, page, text}`. The `text` is a verbatim quote, and the span's ID is `doc:page:hash(quote)`. Because it doesn't depend on database IDs, it survives database rebuilds. `validate` re-checks every quote against the current chunker.

**Expanding to about 100 examples:**
1. Add a document. Pages are separated by form-feed (`\f`) characters. Put its SHA-256 in `corpus.documents`, and run `prepare-corpus --live` on a fresh evaluation database.
2. For each new question:
   - read the source pages;
   - write the reference answer from them;
   - copy short verbatim quotes as evidence, ideally under `CHUNK_OVERLAP` characters each;
   - set `review_status: "draft"`.
3. Run `validate`. It rejects quotes that aren't on the stated page, or that don't fall inside a single chunk.
4. Have a second person check each draft against the documents, then set it to `"reviewed"`. Runs include drafts only with `--include-drafts`.
5. Spread the examples across slices, with at least 10–15 per slice, so that slice metrics and paired CIs mean something. Keep around 20% unanswerable.
6. Bump `dataset_version` and, if documents changed, `corpus.corpus_version`.

### Calibrating judges

LLM judge scores are estimates. A judge from the same model family as the generator may favour its answers.
- Label about 30 outputs by hand on the same 1–5 rubrics.
- Compare those labels with the judge scores: look at agreement and at Spearman correlation.
- Only then trust small score differences.

The `rubric_version` is recorded in `metadata.json`; change it whenever you edit a rubric.

### Run artifacts

Each run writes the following to `eval_results/<run_id>/`. The folder is ignored by Git.
- `metadata.json`: git commit and dirty flag, dataset and corpus hashes, models, retrieval settings, retry budget, rubric version, budget, and any known differences between architectures.
- `results.jsonl`: one line per question and system. It holds answers, chunk IDs and scores, but not chunk text.
- `summary.json`, `comparison.csv` and `report.md`.
