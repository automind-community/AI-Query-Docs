"""
SQLAlchemy engine and session factory for Supabase PostgreSQL.

Usage:
    from database.connection import test_connection, get_engine

    test_connection()          # quick connectivity check
    engine = get_engine()      # engine for models / queries
"""

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from database.config import settings

_engine = None
_session_factory = None


def get_engine():
    """
    Create (once) and return the SQLAlchemy engine.

    The engine is cached so repeated calls reuse the same connection pool.
    pool_pre_ping=True avoids errors when Supabase closes idle connections,
    which the session pooler does after ~a minute of inactivity.
    """
    global _engine
    if _engine is None:
        settings.validate_database_url()
        _engine = create_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
        )
    return _engine


def get_session_factory():
    """Return a session factory bound to the shared engine."""
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(bind=get_engine())
    return _session_factory


def test_connection() -> bool:
    """
    Verify connectivity by running a trivial query.

    Prints a friendly diagnostic and returns True on success, False on failure
    (so it can be used both from the CLI and from tests without raising).
    """
    try:
        settings.validate_database_url()
    except ValueError as exc:
        print(f"[DB CONFIG] {exc}")
        return False

    try:
        engine = get_engine()
        with engine.connect() as conn:
            version = conn.execute(text("SELECT version();")).scalar_one()
            print("[DB OK] Connected to:", version.split(",")[0])
            # Check the pgvector extension is available (required later).
            pgvector = conn.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'vector';")
            ).scalar()
            if pgvector:
                print("[DB OK] pgvector extension is enabled.")
            else:
                print(
                    "[DB WARN] pgvector extension is NOT enabled. "
                    "Run 'CREATE EXTENSION IF NOT EXISTS vector;' in Supabase "
                    "(Dashboard -> SQL Editor) or see database/docs/DATABASE_SETUP.md."
                )
        return True
    except SQLAlchemyError as exc:
        print(f"[DB ERROR] Could not connect: {exc.__class__.__name__}: {exc}")
        return False


if __name__ == "__main__":
    success = test_connection()
    raise SystemExit(0 if success else 1)
