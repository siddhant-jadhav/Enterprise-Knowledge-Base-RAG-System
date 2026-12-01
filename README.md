# Enterprise Knowledge Base & Hybrid RAG Assistant (`enterprise-hybrid-rag-rbac`)

A production-oriented, multi-tenant **Retrieval-Augmented Generation (RAG) & Personal/Enterprise AI Assistant** built with **Python, FastAPI, Qdrant, Redis Stack, LangChain, RAGAS, and Docker**.

Unlike basic document-only chatbots, this system unifies **unstructured document retrieval** (PDFs and technical Markdown docs) with **structured relational database querying** (read-only SQL) behind an intelligent query router—enforcing strict **Role-Based Access Control (RBAC)**, anti-hallucination citation guardrails, role-isolated semantic caching, and automated RAGAS evaluation.

---

## Project Vision & Objectives

This project bridges the gap between raw foundation models and safe, auditable enterprise deployment by solving five core engineering challenges:

1. **Unified Unstructured + Structured Knowledge Retrieval**
   - Query unstructured documentation (PDFs, architecture guides, internal policies) and live relational databases (exact lookups, operational records, SQL aggregations) from a single assistant interface.
   - Route incoming user prompts dynamically to **Vector Search**, **Read-Only SQL**, or **Hybrid (Both)** based on query intent.

2. **Zero-Leakage Multi-Tenant Security (RBAC)**
   - Enforce metadata pre-filtering (`tenant_id` and `allowed_roles`) directly inside Qdrant *before* vector similarity computation so restricted chunks are never retrieved or leaked.
   - Enforce read-only database permissions, parameterized query execution, and row-level tenant/user isolation on the SQL retrieval path.
   - Partition Redis semantic cache namespaces by `tenant_id` + deterministic role-set hash so lower-privilege users (e.g., `intern`) can never trigger a semantic cache hit on restricted `admin` answers.

3. **High-Precision Two-Stage Hybrid Retrieval**
   - Combine **dense semantic embeddings** (conceptual similarity) with **sparse BM25 keyword vectors** (exact error codes, SKUs, acronyms) using Qdrant's native **Reciprocal Rank Fusion (RRF)** to retrieve the top 25 candidates.
   - Re-score those 25 candidates with a **Cross-Encoder reranker** (`BAAI/bge-reranker-base` / `ms-marco-MiniLM-L-6-v2`) to pass only the top 4–5 highest-signal chunks to the LLM.

4. **Strict Citation Grounding & Anti-Hallucination Guardrails**
   - Constrain generation (`temperature=0.0` + Pydantic structured outputs) so every factual claim must include inline `[doc_id:chunk_id]` citations (or verified SQL result references).
   - Enforce an explicit refusal fallback when retrieved context lacks supporting evidence.

5. **Production Latency, Cost Efficiency & Automated Benchmarking**
   - Reduce **p95 query latency by 42%** and **LLM token spend by 35%** via permission-scoped Redis semantic caching (`cosine similarity >= 0.93` with configurable TTL).
   - Validate retrieval and generation quality continuously with an automated **RAGAS** evaluation pipeline targeting a **>= 0.89 Faithfulness score**.

---

## Target Benchmarks & Key Metrics

| Metric | Target / Benchmark | Mechanism |
| :--- | :--- | :--- |
| **RAGAS Faithfulness** | **>= 0.89** | Pydantic structured citations (`[doc_id:chunk_id]`), `temperature=0.0`, strict context-only prompting |
| **p95 Query Latency** | **-42% reduction** | Role-isolated Redis Stack semantic cache (`similarity >= 0.93`) bypassing retrieval + LLM calls |
| **LLM Token Spend** | **-35% reduction** | Semantic cache hits on repeated/paraphrased queries + top-5 Cross-Encoder context pruning |
| **Cross-Role Data Leakage** | **0%** | Qdrant payload pre-filtering (`tenant_id`, `allowed_roles`) + role-partitioned Redis cache keys |
| **SQL Mutation / Injection Risk** | **0%** | Dedicated read-only DB role, AST/keyword query validator (`SELECT`-only), row-level filtering |

---

## System Architecture

```text
                        ┌─────────────────────────────────────────┐
                        │           Client / Swagger UI           │
                        │  Headers: X-Tenant-ID, X-User-Roles,    │
                        │           X-Session-ID                  │
                        └────────────────────┬────────────────────┘
                                             │
                                             ▼
                        ┌─────────────────────────────────────────┐
                        │          FastAPI Gateway (/query)        │
                        │   RBAC Context & Session Memory Loader  │
                        └────────────────────┬────────────────────┘
                                             │
                                             ▼
                     ┌───────────────────────────────────────────────┐
                     │    Role-Scoped Redis Semantic Cache Lookup    │
                     │  Namespace: sha256(tenant_id + sorted_roles)  │
                     └───────────────┬───────────────┬───────────────┘
                           Cache Hit │               │ Cache Miss
                                     ▼               ▼
                       ┌──────────────────┐  ┌───────────────────────────────┐
                       │ Return Grounded  │  │      Intelligent Router       │
                       │ Cached Response  │  │ (Vector Search | SQL | Both)  │
                       └──────────────────┘  └───────┬───────────────┬───────┘
                                                     │               │
                        ┌────────────────────────────┘               └────────────────────────────┐
                        ▼                                                                         ▼
        ┌───────────────────────────────┐                                         ┌───────────────────────────────┐
        │   Unstructured Vector Path    │                                         │     Structured SQL Path       │
        │ 1. Qdrant RBAC Pre-Filter     │                                         │ 1. Schema Inspection          │
        │ 2. Dense + BM25 RRF (Top 25)  │                                         │ 2. Read-Only Guardrail Check  │
        │ 3. Cross-Encoder Rerank (Top5)│                                         │ 3. Parameterized SELECT Query │
        └───────────────┬───────────────┘                                         └───────────────┬───────────────┘
                        │                                                                         │
                        └────────────────────────────┬────────────────────────────┘
                                                     ▼
                        ┌─────────────────────────────────────────┐
                        │      Grounded LLM Generation Layer      │
                        │  • Pydantic Schema Enforcement          │
                        │  • Inline [doc_id:chunk_id] Citations   │
                        │  • Insufficient-Context Refusal Guard   │
                        └────────────────────┬────────────────────┘
                                             │
                                             ▼
                        ┌─────────────────────────────────────────┐
                        │   Write to Role-Scoped Cache & Return   │
                        │   (Logs latency_ms, tokens, cache_hit)  │
                        └─────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language & Validation** | Python 3.11+, Pydantic v2 | Core application logic, strict request/response schemas, structured LLM outputs |
| **API Framework** | FastAPI, Uvicorn | Async REST endpoints (`POST /ingest`, `POST /query`) and OpenAPI docs (`/docs`) |
| **Chunking & Orchestration** | LangChain (`langchain-text-splitters`), Structured Tool Calling | Section-aware document chunking and multi-source query routing |
| **Vector Database** | Qdrant (`qdrant-client`) | Native dense + sparse vector storage, payload indexing, and RBAC pre-filtering |
| **Embeddings & Reranking** | FastEmbed (Dense + BM25), Sentence-Transformers | Hybrid vector generation and Cross-Encoder second-stage reranking |
| **Relational Database** | PostgreSQL / SQLite, SQLAlchemy | Structured operational data storage queried via read-only DB credentials |
| **Cache & Session Memory** | Redis Stack (`redis-py`) | Role-partitioned semantic vector caching (RediSearch) and multi-turn chat state |
| **Evaluation & Testing** | RAGAS, `pytest`, `httpx` | Automated Faithfulness & Context Precision scoring, RBAC leak tests, latency benchmarks |
| **Infrastructure** | Docker, Docker Compose | Reproducible multi-container orchestration with persistent storage volumes |

---

## Repository Structure

The repository follows a modular `src/` layout for production code alongside a dedicated `learning_labs/` sandbox for isolated, single-tool experimentation before integration:

```text
enterprise-hybrid-rag-rbac/
├── learning_labs/                  # Isolated 25-line scripts & notebooks (1 tool per lab)
│   ├── 00_plain_rag.py             # Minimal NumPy cosine-similarity RAG baseline
│   ├── 01_qdrant_hybrid.py         # In-memory Qdrant dense + BM25 + Cross-Encoder test
│   ├── 02_rbac_filter.py           # Metadata payload pre-filtering verification
│   ├── 03_sql_router.ipynb         # Read-only Text-to-SQL & schema prompt tuning
│   ├── 04_hello_api.py             # Minimal FastAPI + Pydantic endpoint prototype
│   ├── 05_redis_cache.py           # Role-scoped Redis semantic cache & TTL test
│   └── 06_ragas_eval.py            # Standalone RAGAS faithfulness/precision check
├── data/
│   ├── raw_docs/                   # Source PDFs & Markdown docs (gitignored)
│   └── golden_dataset.json         # 30–50 curated Q&A pairs + negative RBAC test cases
├── src/
│   └── assistant/
│       ├── __init__.py
│       ├── config.py               # Environment variable loader, DB URIs, model settings
│       ├── ingestion/
│       │   ├── parser.py           # PDF/Markdown extraction preserving section headers
│       │   └── indexer.py          # Chunking + dense/BM25 embeddings + RBAC metadata upsert
│       ├── retrieval/
│       │   ├── vector_search.py    # Qdrant RBAC pre-filter + RRF hybrid + Cross-Encoder
│       │   └── sql_engine.py       # Read-only DB connection, schema inspector, SQL runner
│       ├── agent/
│       │   ├── router.py           # Classifies intent: PDF search, SQL query, or hybrid
│       │   └── memory.py           # Per-session conversation history stored in Redis
│       ├── guardrails/
│       │   ├── rbac.py             # Tenant/role validation + Redis role-set key hashing
│       │   └── grounding.py        # Read-only SQL check + Pydantic [doc_id:chunk_id] citations
│       ├── cache/
│       │   └── semantic_cache.py   # Role-partitioned Redis semantic cache (TTL + telemetry)
│       └── api/
│           └── main.py             # FastAPI routes: POST /ingest, POST /query, GET /health
├── eval/
│   ├── run_ragas.py                # Automated Faithfulness & Context Precision evaluation suite
│   ├── benchmark_latency.py        # Cache OFF vs. ON p95 latency & token spend profiler
│   └── results/                    # Saved JSON/CSV evaluation and benchmark reports
├── tests/
│   ├── test_rbac.py                # Verifies zero cross-tenant / cross-role leakage
│   ├── test_sql_guardrails.py      # Verifies write/DDL queries are strictly blocked
│   └── test_cache_isolation.py     # Verifies admin cache entries never hit for interns
├── docker-compose.yml              # FastAPI + Qdrant + Redis Stack + Relational DB
├── Dockerfile                      # Container build definition for the FastAPI service
├── .env.example                    # Template for API keys, DB URIs, and cache thresholds
├── .gitignore
└── pyproject.toml                  # Project metadata and pinned dependencies
```

---

## Core Modules Breakdown

- **Ingestion Pipeline (`src/assistant/ingestion/`)**
  - `parser.py`: Extracts text from `.pdf` and `.md` files while preserving document titles and section headings.
  - `indexer.py`: Splits documents using overlapping recursive character chunking, generates both dense and BM25 sparse vectors, attaches `doc_id`, `chunk_id`, `tenant_id`, and `allowed_roles` payloads, and creates Qdrant keyword payload indexes.
- **Hybrid & Structured Retrieval (`src/assistant/retrieval/`)**
  - `vector_search.py`: Executes Qdrant `prefetch` queries filtered by `tenant_id` and `allowed_roles`, fuses dense + sparse results via RRF (top 25), and reranks with a Cross-Encoder (top 5).
  - `sql_engine.py`: Inspects table schemas and runs parameterized `SELECT` queries over a read-only database connection with row-level tenant filtering.
- **Agentic Routing & Memory (`src/assistant/agent/`)**
  - `router.py`: Uses structured LLM tool calling to decide whether a user prompt requires unstructured PDF context, structured database records, or a synthesis of both.
  - `memory.py`: Maintains short-term, session-scoped conversational history in Redis so multi-turn follow-up questions resolve naturally.
- **Security & Grounding Guardrails (`src/assistant/guardrails/`)**
  - `rbac.py`: Validates request identity headers (`X-Tenant-ID`, `X-User-Roles`) and computes deterministic SHA-256 role-set namespaces for cache isolation.
  - `grounding.py`: Rejects non-`SELECT` SQL statements (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`) and enforces Pydantic citation schemas (`[doc_id:chunk_id]`) with an explicit *"insufficient context"* fallback.
- **Semantic Cache & Telemetry (`src/assistant/cache/`)**
  - `semantic_cache.py`: Embeds incoming queries, searches Redis Stack within the user's exact `(tenant_id, role_set)` partition (`cosine similarity >= 0.93`), and records `cache_hit`, `latency_ms`, and `total_tokens`.

---

## Implementation Roadmap

- [ ] **Phase 0 — Foundations & Plain-Python RAG:** Set up repository structure, virtual environment, and minimal NumPy RAG baseline (`learning_labs/00_plain_rag.py`).
- [ ] **Phase 1 — Ingestion & Two-Stage Hybrid Search:** Implement PDF/Markdown parsing, Qdrant dense + BM25 indexing, Cross-Encoder reranking, and `[doc_id:chunk_id]` citation schemas.
- [ ] **Phase 2 — Multi-Tenancy & Metadata RBAC:** Add `tenant_id` and `allowed_roles` payload pre-filtering in Qdrant and verify isolation with `pytest`.
- [ ] **Phase 3 — Relational DB & Query Router:** Build the read-only SQL engine, SQL safety guardrails, and LLM query router for PDF + DB synthesis.
- [ ] **Phase 4 — FastAPI Backend & Session Memory:** Expose `POST /ingest` and `POST /query` with Redis-backed per-session chat memory.
- [ ] **Phase 5 — Docker Compose & Role-Scoped Semantic Cache:** Containerize all services and implement role-isolated Redis semantic caching with latency/token telemetry.
- [ ] **Phase 6 — Automated RAGAS Evaluation & Benchmarks:** Run `eval/run_ragas.py` and `eval/benchmark_latency.py` against `data/golden_dataset.json`, reach `>= 0.89` Faithfulness, and commit benchmark reports.

---

## Getting Started

### 1. Prerequisites
- Python 3.11+
- Docker & Docker Compose
- An LLM API key (e.g., OpenAI, Gemini, or Groq)

### 2. Clone & Configure Environment
```bash
git clone [https://github.com/](https://github.com/)<your-username>/enterprise-hybrid-rag-rbac.git
cd enterprise-hybrid-rag-rbac

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env
# Edit .env with your LLM_API_KEY, QDRANT_URL, REDIS_URL, and READONLY_DATABASE_URL
```

### 3. Start Infrastructure & API via Docker Compose
```bash
docker compose up -d
```
Once running, interactive API documentation is available at `http://localhost:8000/docs`.

### 4. Example API Usage

**Ingest a Role-Restricted Document (`POST /ingest`)**
```bash
curl -X POST "http://localhost:8000/ingest" \
  -H "X-Tenant-ID: acme_corp" \
  -H "X-User-Roles: admin" \
  -F "file=@data/raw_docs/security_architecture.pdf" \
  -F 'allowed_roles=["engineer", "admin"]'
```

**Query Across Docs & Database (`POST /query`)**
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: acme_corp" \
  -H "X-User-Roles: engineer" \
  -H "X-Session-ID: sess_101" \
  -d '{
    "query": "What is our VPN failover policy and how many active production nodes are currently online?"
  }'
```

### 5. Run Security Tests & RAGAS Evaluation
```bash
# Run RBAC isolation, cache partitioning, and SQL guardrail tests
pytest -v

# Run automated RAGAS Faithfulness & Context Precision suite
python eval/run_ragas.py --dataset data/golden_dataset.json --output eval/results/latest_ragas.json

# Run cache OFF vs. ON latency & token spend benchmark
python eval/benchmark_latency.py --queries 100
```
````[cite: 1, 2, 4]
