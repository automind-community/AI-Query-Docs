-- ============================================================
-- AI-Query-Docs: initial schema DRAFT
-- Status: PROVISIONAL - do NOT run blindly against production.
-- Branch: feature/database-setup
--
-- Run order:
--   1. Enable the pgvector extension (Supabase Dashboard -> Database -> Extensions, or SQL below).
--   2. Run documents table DDL.
--   3. Chunks table: WAIT for the document-processing team's final chunk format.
--
-- Design notes at the bottom of this file.
-- ============================================================

-- 1. Vector extension (required for the `vector` column type).
--    Must be enabled before any table using vector columns is created.
CREATE EXTENSION IF NOT EXISTS vector;

-- ------------------------------------------------------------
-- 2. documents
--    One row per uploaded source file.
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename        TEXT NOT NULL,                       -- original file name, e.g. "report.pdf"
    file_type       TEXT,                                -- e.g. "pdf", "docx", "md"
    file_size_bytes BIGINT,                              -- size of the original file
    supabase_path   TEXT,                                -- path in Supabase Storage bucket (if stored)
    metadata        JSONB DEFAULT '{}'::jsonb,           -- flexible extra metadata (title, author, etc.)
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ------------------------------------------------------------
-- 3. chunks  (PROVISIONAL)
--
--    !! PENDING CONFIRMATION from the document-processing team !!
--    The final chunk shape (fields, page semantics, embedding
--    dimensions and embedding model) is not yet fixed. This DDL is
--    a draft so we can review structure; it WILL change.
--
--    Embedding dimensions intentionally left unspecified here.
--    A vector column REQUIRES a fixed dimension, e.g. vector(1536)
--    for OpenAI text-embedding-3-small. Once the embedding model is
--    chosen, replace 1536 with the actual dimension before creating.
--
--    Vector index also deferred: the right index type (HNSW vs IVFFlat)
--    and distance metric (cosine vs inner product) depend on the
--    embedding model's output normalization. Add after confirmation.
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunks (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT,                                     -- order of the chunk within the document
    text        TEXT NOT NULL,
    page_number INT,                                     -- may become int[] if chunks span pages
    embedding   vector(1536),                            -- PROVISIONAL DIMENSION - see note above
    metadata    JSONB DEFAULT '{}'::jsonb,               -- spare fields from the processing team
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_documents_filename ON documents (filename);

-- ============================================================
-- DESIGN NOTES / DECISIONS
--
-- 1. UUID primary keys (gen_random_uuid) - Supabase convention,
--    safe to expose in APIs, no ID guessing across tenants.
-- 2. TIMESTAMPTZ for created_at - unambiguous timezone handling.
-- 3. JSONB metadata columns - absorb unknown fields from the
--    document-processing team without schema churn.
-- 4. ON DELETE CASCADE from chunks to documents - deleting a document
--    removes its chunks automatically (avoids orphaned vectors).
-- 5. chunk_index - lets us reconstruct document order and show
--    "chunk 4 of 23" in citations.
-- 6. PENDING: embedding dimension, page_number type, possible
--    extra columns (section, heading, bbox), vector index type.
-- ============================================================
