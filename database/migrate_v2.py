"""
Day 3 schema migration: add embedding vector(384) column to chunks table.

The live Supabase schema (as of Day 3 inspection) only has:
    chunks: id, document_id, text, page_number, created_at

This script adds the missing columns that our ORM model expects:
    - embedding  vector(384)   — 384-dim float vector from all-MiniLM-L6-v2
    - chunk_index integer       — position within parent document
    - metadata   jsonb          — spare fields bag

All statements are idempotent (IF NOT EXISTS / DO NOTHING) so the script
is safe to run multiple times.

USAGE:
    python -m database.migrate_v2

Pre-requisites:
    - DATABASE_URL set in .env
    - pgvector extension already enabled in Supabase:
        Dashboard → Database → Extensions → vector → Enable
      or via SQL Editor:
        CREATE EXTENSION IF NOT EXISTS vector;
"""

from __future__ import annotations

import sys

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from database.config import settings
from database.connection import get_engine

# SQL statements executed in order.
# Each is idempotent so the migration can be re-run safely.
MIGRATION_STEPS: list[tuple[str, str]] = [
    (
        "Enable pgvector extension",
        "CREATE EXTENSION IF NOT EXISTS vector;",
    ),
    (
        "Add documents.file_type column",
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS file_type text;",
    ),
    (
        "Add documents.file_size_bytes column",
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS file_size_bytes bigint;",
    ),
    (
        "Add documents.supabase_path column",
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS supabase_path text;",
    ),
    (
        "Add documents.metadata column",
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS metadata jsonb DEFAULT '{}'::jsonb;",
    ),
    (
        "Add chunk_index column",
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS chunk_index integer;",
    ),
    (
        "Add metadata column",
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS metadata jsonb DEFAULT '{}'::jsonb;",
    ),
    (
        "Add embedding column (vector 384)",
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector(384);",
    ),
    (
        "Create index on chunks.document_id",
        "CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks (document_id);",
    ),
    (
        "Create index on documents.filename",
        "CREATE INDEX IF NOT EXISTS idx_documents_filename ON documents (filename);",
    ),
]


def run_migration(dry_run: bool = False) -> bool:
    """
    Apply all migration steps against the configured Supabase database.

    Args:
        dry_run: If True, print the SQL but do not execute it.

    Returns:
        True on success, False if any step failed.
    """
    try:
        settings.validate_database_url()
    except ValueError as exc:
        print(f"[MIGRATE ERROR] {exc}")
        return False

    engine = get_engine()
    success = True

    with engine.connect() as conn:
        for description, sql in MIGRATION_STEPS:
            print(f"\n[MIGRATE] {description}")
            print(f"          SQL: {sql}")
            if dry_run:
                print("          (dry-run — skipped)")
                continue
            try:
                conn.execute(text(sql))
                conn.commit()
                print("          OK")
            except SQLAlchemyError as exc:
                print(f"          FAILED: {exc.__class__.__name__}: {exc}")
                success = False
                # Continue attempting remaining steps rather than aborting.

    if success:
        print("\n[MIGRATE] All steps completed successfully.")
    else:
        print("\n[MIGRATE] One or more steps failed — review output above.")

    return success


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    if dry_run:
        print("[MIGRATE] Dry-run mode — SQL will be printed but not executed.\n")
    ok = run_migration(dry_run=dry_run)
    sys.exit(0 if ok else 1)
