# AI-Query-Docs

AI-powered document question-answering system. Ask questions about your uploaded documents and get sourced, cited answers.

## Stack

- **Backend:** Python
- **Database:** Supabase PostgreSQL + pgvector
- **ORM:** SQLAlchemy
- **LLM / Embeddings:** TBD

## Project Workflow

1. Document processing (separate module)
2. Database integration ← _current stage (Day 1)_
3. Embeddings & vector storage
4. Retrieval
5. LLM answer generation & citations

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env        # then fill in your Supabase credentials
python -m database.connection   # test the database connection
```

See [database/docs/DATABASE_SETUP.md](database/docs/DATABASE_SETUP.md) for full setup instructions, schema details, and pending decisions.
