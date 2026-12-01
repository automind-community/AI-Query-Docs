# Database Setup – AI-Query-Docs

## Overview

This document explains how to configure and test the Supabase PostgreSQL database for the AI-Query-Docs backend.

---

## 1. Required Dependencies

Install via pip:

```bash
pip install -r requirements.txt
```

| Package | Purpose |
|---|---|
| `sqlalchemy` | ORM and connection management |
| `psycopg2-binary` | PostgreSQL driver used by SQLAlchemy |
| `python-dotenv` | Loads `.env` into environment variables |

> `pgvector` (Python helper) and `supabase` (SDK) are included in `requirements.txt` as comments — uncomment them in a later sprint when embeddings and storage are implemented.

---

## 2. Environment Configuration

1. Copy the example file:

   ```bash
   cp .env.example .env
   ```

2. Open `.env` and fill in real values (see below for where to find them).

```dotenv
DATABASE_URL=postgresql+psycopg2://postgres.[PROJECT_REF]:[PASSWORD]@aws-0-[REGION].pooler.supabase.com:5432/postgres
SUPABASE_URL=https://[PROJECT_REF].supabase.co
SUPABASE_ANON_KEY=[your_anon_key]
SUPABASE_PROJECT_REF=[your_project_ref]
```

**Important:** `.env` is in `.gitignore`. Never commit it.

---

## 3. Where to Find Your Supabase Credentials

| Variable | Location in Supabase Dashboard |
|---|---|
| `DATABASE_URL` | Project Settings → Database → Connection string (URI) |
| `SUPABASE_URL` | Project Settings → API → Project URL |
| `SUPABASE_ANON_KEY` | Project Settings → API → Project API keys → `anon public` |
| `SUPABASE_PROJECT_REF` | The ID in your Supabase project URL, e.g. `abcdefghijkl` |

For the connection string, use the **Session pooler** URI. The host will look like:
`aws-0-eu-central-1.pooler.supabase.com` (varies by region). Port is `5432`.

---

## 4. Required pgvector Extension

The `chunks` table stores vector embeddings. Before running the schema, enable pgvector in Supabase:

**Option A – Supabase Dashboard:**
Navigate to: **Database → Extensions → Search "vector" → Enable**

**Option B – SQL Editor:**
```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

---

## 5. Schema: documents and chunks

### documents

Stores one row per uploaded source file.

| Column | Type | Notes |
|---|---|---|
| `id` | `uuid` | PK, auto-generated |
| `filename` | `text` | Original file name |
| `file_type` | `text` | e.g. `pdf`, `docx` |
| `file_size_bytes` | `bigint` | Optional |
| `supabase_path` | `text` | Storage path in Supabase bucket |
| `metadata` | `jsonb` | Flexible extra fields |
| `created_at` | `timestamptz` | Auto-set on insert |

### chunks ⚠️ PROVISIONAL

**This schema is a draft.** Final structure depends on the document-processing team's output format.

| Column | Type | Notes |
|---|---|---|
| `id` | `uuid` | PK, auto-generated |
| `document_id` | `uuid` | FK → documents.id |
| `chunk_index` | `int` | Position within document |
| `text` | `text` | The chunk text |
| `page_number` | `int` | May become `int[]` |
| `embedding` | `vector(1536)` | **Dimension is provisional** |
| `metadata` | `jsonb` | Spare fields from processing |
| `created_at` | `timestamptz` | Auto-set on insert |

**Pending decisions:**

- Embedding dimension (depends on model choice — OpenAI, Cohere, local, etc.)
- Whether `page_number` should be a range/array (chunks spanning pages)
- Additional fields the processing team may need (section heading, bounding box, etc.)
- Vector index type (HNSW vs IVFFlat) and distance metric

> **Do not apply the `chunks` DDL to production until the document-processing team's format is confirmed.**

To run the draft schema (development only):
```sql
-- In Supabase Dashboard -> SQL Editor, paste the contents of:
database/schema.sql
```

---

## 6. How to Test the Database Connection

After filling in `.env`:

```bash
python -m database.connection
```

Expected output on success:
```
[DB OK] Connected to: PostgreSQL 15.x on ...
[DB OK] pgvector extension is enabled.
```

If pgvector is not enabled yet:
```
[DB WARN] pgvector extension is NOT enabled. Run 'CREATE EXTENSION IF NOT EXISTS vector;' ...
```

---

## 7. Project Structure (database module)

```
AI-Query-Docs/
├── .env.example          # Template for local secrets
├── .gitignore            # Excludes .env
├── requirements.txt      # Python dependencies
└── database/
    ├── __init__.py
    ├── config.py         # Reads env vars via python-dotenv
    ├── connection.py     # SQLAlchemy engine, session factory, test_connection()
    ├── schema.sql        # Draft DDL (documents + provisional chunks)
    └── docs/
        └── DATABASE_SETUP.md   # This file
```

---

## 8. Pending / Decisions Requiring Approval

| Item | Status | Owner |
|---|---|---|
| Embedding model selection (dimension) | Pending | Team Lead |
| Final chunk structure | Pending | Document-processing team |
| `page_number` as int vs int[] | Pending | Document-processing team |
| Additional chunk metadata fields | Pending | Document-processing team |
| Vector index type (HNSW / IVFFlat) | Pending | Team Lead |
| Supabase Storage bucket setup | Not started | Backend team |
| Access control / RLS policies | Not started | Team Lead |
