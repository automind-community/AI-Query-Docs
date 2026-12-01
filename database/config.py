"""
Central configuration module.

Reads all settings from environment variables (loaded from a local .env file
if present). No credentials are ever hardcoded here.
"""

import os

from dotenv import load_dotenv

# Load variables from .env into the process environment (does nothing if missing).
load_dotenv()


class Settings:
    """Simple settings holder, populated once at import time."""

    def __init__(self) -> None:
        # Required: full SQLAlchemy connection string to Supabase Postgres.
        self.database_url: str = os.getenv("DATABASE_URL", "")

        # Optional: used later for Supabase storage / auth APIs.
        self.supabase_url: str = os.getenv("SUPABASE_URL", "")
        self.supabase_anon_key: str = os.getenv("SUPABASE_ANON_KEY", "")
        self.supabase_project_ref: str = os.getenv("SUPABASE_PROJECT_REF", "")

    def validate_database_url(self) -> None:
        """Raise a clear, actionable error if DATABASE_URL is not configured."""
        if not self.database_url:
            raise ValueError(
                "DATABASE_URL is not set. Copy .env.example to .env and fill in "
                "your Supabase connection string "
                "(Dashboard -> Project Settings -> Database -> Connection string)."
            )


settings = Settings()
