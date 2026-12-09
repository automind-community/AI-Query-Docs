# AI QueryDocs — Day 7 Backend Demo Guide

> **Role:** AI Engineer (Backend & Database) — Muniba
> **Date:** Day 7 Sprint Demo
> **Branch:** `fix/retrieval-bugs`
> **Status:** All automated tests passing (459 passed, 10 skipped, 0 failed)

---

## Table of Contents

1. [Backend Architecture Overview](#1-backend-architecture-overview)
2. [Complete RAG Workflow](#2-complete-rag-workflow)
3. [Pre-Demo Configuration](#3-pre-demo-configuration)
4. [Database Migration](#4-database-migration)
5. [Starting the Backend](#5-starting-the-backend)
6. [API Endpoints Reference](#6-api-endpoints-reference)
7. [Step-by-Step Demo Instructions](#7-step-by-step-demo-instructions)
8. [Demo Scenarios with Expected Outputs](#8-demo-scenarios-with-expected-outputs)
9. [How Citations Work](#9-how-citations-work)
10. [Troubleshooting](#10-troubleshooting)
11. [Automated Test Results](#11-automated-test-results)
12. [Known Limitations](#12-known-limitations)
13. [Live Verification](#13-live-verification)
14. [Live Demo Checklist](#14-live-demo-checklist)

---

## 1. Backend Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        AI QueryDocs Backend                          │
│                                                                      │
│  POST /upload ──► validate_upload()                                  │
│                       │                                              │
│                       ▼                                              │
│               extract_text()  ◄── PyMuPDF / UTF-8 TXT               │
│               chunk_pages()   ◄── word-window (300w, 50w overlap)   │
│               EmbeddingService ◄── all-MiniLM-L6-v2  (384-dim)     │
│               Supabase PostgreSQL + pgvector                         │
│                       │                                              │
│  POST /ask ───► RAGQAService                                         │
│                       │                                              │
│               EmbeddingService.embed_one(question)                   │
│               search_similar_chunks()  ◄── pgvector cosine          │
│               min_score filter (default 0.30)                        │
│               AnswerService  ◄── Groq openai/gpt-oss-120b           │
│               CitationBuilder ◄── DB-backed page numbers only       │
│                       │                                              │
│               AskResponse { answer, sources }                        │
└─────────────────────────────────────────────────────────────────────┘
```

### Module Map

| Module | Location | Purpose |
|---|---|---|
| API layer | `api/` | FastAPI routes, schemas, middleware |
| Pipeline | `api/services/pipeline.py` | Ingest / delete / answer orchestration |
| RAG service | `api/services/rag.py` | Retrieve → threshold → LLM → cite |
| Extraction | `extraction/extractor.py` | PDF (PyMuPDF) & TXT text extraction |
| Chunking | `chunking/chunker.py` | Word-window sliding chunker |
| Embeddings | `embeddings/service.py` | Sentence-transformers 384-dim vectors |
| Retrieval | `retrieval/service.py` | pgvector cosine similarity + min_score |
| LLM | `llm/service.py` | Groq chat completion |
| Citations | `llm/citations.py` | Deduplication, numbering, DB-sourced pages |
| DB models | `database/models.py` | SQLAlchemy ORM (`Document`, `Chunk`) |
| DB CRUD | `database/crud.py` | All database read/write operations |
| Config | `api/config.py` | Pydantic settings from env |

---

## 2. Complete RAG Workflow

### Upload path  (`POST /upload`)

```
Client → POST /upload (multipart PDF/TXT, max 10 MB)
    │
    ├─ validate_upload()          validates extension, size, encoding, PDF header
    ├─ ingest_document()
    │       ├─ extract_text()     PyMuPDF → [{page: int, text: str}, …]
    │       ├─ chunk_pages()      [{text, page, index}, …]  (300 words, 50 overlap)
    │       ├─ EmbeddingService   embed_chunks() → 384-dim float32 vectors
    │       └─ database.crud      create_document() + create_chunk() × N
    └─ InMemoryDocumentStore      stores record + raw bytes in memory
```

**Upload status values in response:**
- `"stored_mock"` — DATABASE_URL not configured; file stored in `InMemoryDocumentStore` (in-memory only, lost on restart).
- `"indexed"` — Full pipeline succeeded; embeddings and chunks persisted in Supabase. Document metadata and raw bytes remain in `InMemoryDocumentStore` and are lost on restart.
- `"failed"` — Extraction/embedding/DB error; file stored in memory but not searchable.

### Question path  (`POST /ask`)

```
Client → POST /ask { "question": "…" }
    │
    ├─ RAGQAService.answer()
    │       ├─ EmbeddingService.embed_one(question)   → 384-dim query vector
    │       ├─ search_similar_chunks()                 pgvector <=> cosine
    │       ├─ min_score filter (default 0.30)
    │       │       ├─ [empty] → NOT_FOUND_ANSWER  (no LLM call)
    │       │       └─ [relevant chunks] →
    │       ├─ AnswerService.answer()                  Groq LLM
    │       └─ CitationBuilder.build()                 deduplicate by (doc, page)
    └─ AskResponse { answer: str, sources: [{doc, page, snippet}] }
```

**QA mode selection (`QA_MODE=auto`):**

| DATABASE_URL | GROQ_API_KEY | Active service |
|---|---|---|
| ✅ Set | ✅ Set | `RAGQAService` — full RAG pipeline |
| ✅ Set | ❌ Missing | `MockQAService` — hardcoded demo answer |
| ❌ Missing | any | `MockQAService` — hardcoded demo answer |

---

## 3. Pre-Demo Configuration

> **Never commit `.env` to git.** It is in `.gitignore`. Values are loaded at startup only.

### 3.1 Get the Session Pooler connection string

1. Open [Supabase Dashboard](https://supabase.com/dashboard) → your project.
2. Go to **Project Settings → Database → Connection string**.
3. Select **URI** and choose the **Session pooler** tab (not the direct connection).
4. The host will look like: `aws-0-[region].pooler.supabase.com` on port `5432`.

### 3.2 Get a Groq API key

1. Sign in at [console.groq.com/keys](https://console.groq.com/keys).
2. Create a new key.

### 3.3 Configure `.env`

Open `.env` in the project root and fill in the two required values:

```dotenv
# Replace the placeholders — do NOT commit this file
DATABASE_URL=postgresql+psycopg2://postgres.[PROJECT_REF]:[PASSWORD]@aws-0-[REGION].pooler.supabase.com:5432/postgres
GROQ_API_KEY=gsk_...
```

Leave all other lines as-is or use defaults from `.env.example`.

> **Note:** The `GROQ_MODEL` defaults to `openai/gpt-oss-120b`. To use a different model (e.g. `llama-3.3-70b-versatile`) add: `GROQ_MODEL=llama-3.3-70b-versatile`

---

## 4. Database Migration

The migration adds all required columns to the Supabase schema. It is **idempotent** (safe to run multiple times).

```bash
# Verify DATABASE_URL is set, then run:
python -m database.migrate_v2

# Expected output:
# [MIGRATE] Enable pgvector extension          OK
# [MIGRATE] Add documents.file_type column     OK
# [MIGRATE] Add documents.file_size_bytes column OK
# [MIGRATE] Add documents.metadata column      OK
# [MIGRATE] Add chunk_index column             OK
# [MIGRATE] Add embedding column (vector 384)  OK
# …
# [MIGRATE] All steps completed successfully.
```

Verify connectivity separately:

```bash
python -m database.connection

# Expected output:
# [DB OK] Connected to: PostgreSQL 17.12 on …
# [DB OK] pgvector extension is enabled.
```

---

## 5. Starting the Backend

### Install dependencies

```bash
pip install -r requirements.txt
```

### Start the FastAPI server

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Expected startup output:

```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
INFO:     Application startup complete.
```

### Verify startup

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "app": "AI QueryDocs",
  "environment": "development"
}
```

### Interactive API documentation

Open in browser: **http://127.0.0.1:8000/docs**

---

## 6. API Endpoints Reference

### `GET /health`

Returns service liveness and environment metadata.

**Response:**
```json
{ "status": "ok", "app": "AI QueryDocs", "environment": "development" }
```

---

### `POST /upload`

Uploads a PDF or TXT file, validates it, and indexes it for retrieval.

**Request:** `multipart/form-data` with field `file` (single file, max 10 MB, `.pdf` or `.txt`)

**Response (201):**
```json
{
  "document": {
    "doc_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "filename": "annual_report.pdf",
    "file_type": "PDF",
    "size_bytes": 204800,
    "uploaded_at": "2026-11-28T10:30:00Z",
    "status": "indexed"
  },
  "message": "Document stored and indexed (42 chunks)."
}
```

**Status field values:**
- `"indexed"` — Successfully extracted, embedded and stored in Supabase.
- `"stored_mock"` — Database not configured; in-memory only (lost on restart).
- `"failed"` — Pipeline error; document stored in memory but not searchable.

**Error responses:**
- `400` — Invalid file (unsupported extension, scanned PDF, bad encoding, empty).
- `409` — Duplicate filename (case-insensitive).
- `413` — File exceeds 10 MB limit.

---

### `GET /documents`

Returns all uploaded document metadata, newest first.

**Response (200):**
```json
{
  "documents": [
    {
      "doc_id": "3fa85f64-…",
      "filename": "annual_report.pdf",
      "file_type": "PDF",
      "size_bytes": 204800,
      "uploaded_at": "2026-11-28T10:30:00Z",
      "status": "indexed"
    }
  ],
  "total": 1
}
```

---

### `DELETE /documents/{doc_id}`

Removes a document record and its vector embeddings from Supabase.

**Response (200):**
```json
{
  "doc_id": "3fa85f64-…",
  "deleted": true,
  "message": "Document deleted."
}
```

**Error responses:**
- `404` — Document ID not found.

---

### `POST /ask`

Asks a question against all indexed documents using the full RAG pipeline.

**Request:**
```json
{ "question": "What were the main revenue drivers in Q3?" }
```

**Response (200) — answer found:**
```json
{
  "answer": "According to the report, revenue grew by 18% in Q3, driven primarily by the expansion of the cloud services division [1].",
  "sources": [
    {
      "doc": "annual_report.pdf",
      "page": 7,
      "snippet": "Revenue grew by 18% in Q3, primarily driven by cloud services expansion and new enterprise contracts."
    }
  ]
}
```

**Response (200) — not found:**
```json
{
  "answer": "The answer to your question could not be found in the provided documents.",
  "sources": []
}
```

**Error responses:**
- `422` — Empty or whitespace-only question.
- `503` — GROQ_API_KEY not configured (returned when RAG mode is forced but key is absent).

---

## 7. Step-by-Step Demo Instructions

### Step 1 — Verify the server is running

```bash
curl http://127.0.0.1:8000/health
```

### Step 2 — Upload a sample document

Use one of the provided samples from the `samples/` folder:

```bash
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@samples/sample_multipage.pdf"
```

Note the `doc_id` in the response. The `status` field tells you whether indexing succeeded.

### Step 3 — Confirm the document is listed

```bash
curl http://127.0.0.1:8000/documents
```

### Step 4 — Ask a question whose answer is in the document

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the document?"}'
```

### Step 5 — Ask a question unrelated to any uploaded document

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the boiling point of tungsten?"}'
```

Expected: `NOT_FOUND_ANSWER` with `"sources": []`.

### Step 6 — Demonstrate error handling

```bash
# Empty question (HTTP 422)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "   "}'

# Unsupported file type (HTTP 400)
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@/path/to/document.docx"

# Duplicate upload (HTTP 409)
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@samples/sample_multipage.pdf"
```

### Step 7 — Delete the document

```bash
curl -X DELETE http://127.0.0.1:8000/documents/<doc_id>
```

---

## 8. Demo Scenarios with Expected Outputs

### Scenario A — Relevant answer with citation

**Setup:** Upload `samples/sample_multipage.pdf` or any PDF with extractable text.

**Question:**
```json
{ "question": "What is the main topic of the document?" }
```

**Expected response shape:**
```json
{
  "answer": "<LLM-generated answer based on document content> [1].",
  "sources": [
    {
      "doc": "sample_multipage.pdf",
      "page": 1,
      "snippet": "<first ~200 chars of the most relevant chunk>"
    }
  ]
}
```

**Key points to highlight:**
- `answer` contains inline citation marker `[1]`.
- `sources[0].page` matches the actual page in the PDF — sourced from the database, never guessed by the LLM.
- `sources[0].doc` is the exact filename as uploaded.

---

### Scenario B — Not found in documents

**Setup:** Any indexed document is present, but the question is unrelated.

**Question:**
```json
{ "question": "What is the speed of light in a vacuum?" }
```

**Expected response:**
```json
{
  "answer": "The answer to your question could not be found in the provided documents.",
  "sources": []
}
```

**Key points to highlight:**
- Groq is **not called** — no LLM quota used.
- The threshold filter (`RETRIEVAL_MIN_SCORE=0.30`) determined that no retrieved chunk was sufficiently relevant.
- `sources` is an empty array, never fabricated.

---

### Scenario C — Multiple documents, highest-relevance source cited

**Setup:** Upload two or more documents.

**Question:** Ask something that appears in one but not the other.

**Expected behaviour:**
- Only the relevant document appears in `sources`.
- Chunks from other documents do not appear, even if they were retrieved.
- Multiple pages from the same document merge into one citation entry.

---

### Scenario D — Invalid uploads (error handling)

| Input | Expected status | Expected `detail` fragment |
|---|---|---|
| `.docx` file | `400` | `extension` |
| Scanned PDF (no text) | `400` | `could not be read as text` |
| File > 10 MB | `413` | `limit` |
| Duplicate filename | `409` | `already exists` |
| Two files in one request | `400` | (multipart field limit) |
| Empty question | `422` | `question` |

---

## 9. How Citations Work

### Source of truth: the database, never the LLM

Citations are built entirely from `RetrievalResult` objects produced by the retrieval layer. The LLM generates the answer prose only. It never contributes to:

- Document filenames (`doc`)
- Page numbers (`page`)
- Chunk snippets (`snippet`)

### Deduplication by (document, page)

If two chunks from the same document and same page are both retrieved, `CitationBuilder` merges them into one `SourceItem`. Their snippets are joined with ` … `.

### Page number guarantee

```
pgvector query → Chunk.page_number (DB field, 1-based)
                     ↓
            CitationBuilder.build()
                     ↓
            SourceItem.page  ← always from DB
```

If a chunk was ingested without a page number (`page_number IS NULL`), that citation is **dropped entirely** — the page is never fabricated.

### Citation ordering

Citations are ordered by best cosine similarity score, descending. `[1]` is always the highest-relevance source.

---

## 10. Troubleshooting

### "No such host is known" (database connection error)

**Cause:** `DATABASE_URL` uses the **direct connection** host (`db.xxx.supabase.co`), which is blocked outside Supabase's infrastructure.
**Fix:** Replace with the **Session Pooler** URI from Supabase Dashboard → Project Settings → Database → Connection string (Session pooler tab, port 5432).

### `/ask` always returns `"Test answer [1]"` (mock response)

**Cause:** `QA_MODE=auto` falls back to `MockQAService` when `GROQ_API_KEY` is not set.
**Fix:** Add `GROQ_API_KEY=gsk_...` to `.env` and restart the server.

### Upload returns `"status": "failed"` with indexing message

**Cause:** Database is reachable but the migration has not been run, or the connection is intermittent.
**Fix:** Run `python -m database.migrate_v2` to apply the schema changes. The document is still stored in memory and can be re-indexed.

### Upload returns HTTP 400 "could not be read as text"

**Cause:** The PDF is scanned (image-only) or the TXT file is not UTF-8 encoded.
**Supported:** PDFs with selectable text, UTF-8 / UTF-8-BOM / Windows-1252 TXT files.
**Not supported:** Scanned PDFs, password-protected PDFs, OCR.

### Uploaded documents disappear after server restart

**Cause:** `InMemoryDocumentStore` holds records in process memory. On restart it starts empty.
**Workaround for demo:** Upload all demo documents after starting the server. Keep the server running.

### pgvector extension error

**Fix:** In Supabase Dashboard → Database → Extensions → search "vector" → Enable.
Or via SQL Editor: `CREATE EXTENSION IF NOT EXISTS vector;`

### "GROQ_API_KEY not configured" (HTTP 503)

**Cause:** `QA_MODE=rag` was set explicitly but `GROQ_API_KEY` is absent.
**Fix:** Add the key to `.env` or remove `QA_MODE` to let `auto` mode fall back gracefully.

---

## 11. Automated Test Results

> These are results from the automated test suite run against in-memory SQLite and mocked external services. They do **not** reflect live Supabase or Groq connectivity, which requires `.env` credentials.

**Full test suite result:**

```
459 passed, 10 skipped, 0 failed
```

The 10 skipped tests are intentional opt-in gates that require live credentials
(`RUN_DB_TESTS=1`, `RUN_EMBED_TESTS=1`). All other tests run offline with
in-memory databases and mocked LLM/embedding services.

**Run the full test suite:**
```bash
python -m pytest -v --tb=short
```

---

## 12. Known Limitations

| Limitation | Detail |
|---|---|
| **In-memory document store** | Document metadata and raw file bytes are held in `InMemoryDocumentStore` and are lost after a server restart. Indexed chunks and vector embeddings are persisted in Supabase and survive restarts. |
| **Synchronous ingestion** | Large PDFs block the upload response while chunking and embedding run. No background task queue. |
| **Scanned PDFs not supported** | OCR is out of scope. Only PDFs with selectable text can be indexed. |
| **TXT = single page** | All TXT file content is treated as page 1. No page-level granularity. |
| **Groq rate limits** | `openai/gpt-oss-120b` is subject to Groq's rate limits. High-frequency demos may hit limits. |
| **No auth/access control** | The API has no authentication layer. All endpoints are publicly accessible on the local network. |
| **No re-indexing endpoint** | To update a document's vectors, delete and re-upload it. |
| **min_score threshold** | Default 0.30 works well for `all-MiniLM-L6-v2`. Short or generic questions may produce few results above this threshold. Override with `RETRIEVAL_MIN_SCORE=0.20` in `.env` if needed. |

---

## 13. Live Verification

> The following was verified during Day 7 demo preparation using the
> configured Supabase project and Groq API key. Exact queries and document
> names are omitted; no credentials are reproduced here.

| Check | Result |
|---|---|
| `python -m database.connection` | ✅ Connected — PostgreSQL 17.12 |
| pgvector extension | ✅ Enabled |
| PDF upload (`POST /upload`) | ✅ `"status": "indexed"` — chunks written to Supabase |
| `POST /ask` with in-document question | ✅ Answer returned with `sources` containing DB-backed page number |

---

## 14. Live Demo Checklist

Use this checklist immediately before the demo.

### Pre-demo (at least 10 minutes before)

- [ ] `.env` contains a valid **Session Pooler** `DATABASE_URL` (host: `aws-0-*.pooler.supabase.com`)
- [ ] `.env` contains a valid `GROQ_API_KEY`
- [ ] Migration has been run: `python -m database.migrate_v2`
- [ ] Database connectivity verified: `python -m database.connection` → shows `[DB OK]`
- [ ] Dependencies installed: `pip install -r requirements.txt`
- [ ] Server started: `uvicorn api.main:app --reload --port 8000`
- [ ] Health check passes: `curl http://127.0.0.1:8000/health` → `{"status": "ok", …}`
- [ ] Swagger UI accessible: http://127.0.0.1:8000/docs
- [ ] Demo PDF(s) ready to upload (use `samples/sample_multipage.pdf` or a custom PDF)
- [ ] Sample questions prepared (see Section 8)

### During demo

- [ ] **Scenario A** — Upload PDF → confirm `"status": "indexed"` → ask in-document question → show `answer` + `sources` with page number
- [ ] **Scenario B** — Ask an unrelated question → confirm `NOT_FOUND_ANSWER` + `"sources": []`
- [ ] **Scenario D** — Show one error case (e.g. duplicate upload → 409, or oversized file → 413)
- [ ] **Architecture walkthrough** — Briefly explain the RAG pipeline diagram (Section 2)
- [ ] **Citation integrity** — Point out that `page` in sources comes from the database, not the LLM
- [ ] **Not-found mechanism** — Explain that the LLM is **not called** when no chunk passes the relevance threshold

### Post-demo

- [ ] All five TestNotFoundEndToEnd tests pass individually:
  ```bash
  python -m pytest tests/test_rag.py::TestNotFoundEndToEnd -v -s
  ```
- [ ] Full test suite passes with 0 failures:
  ```bash
  python -m pytest tests/ -q
  ```

---

*Guide prepared by Muniba (AI Engineer) for the AI QueryDocs Day 7 Sprint Demo.*
*Do not commit `.env` or any file containing API keys or database credentials.*
