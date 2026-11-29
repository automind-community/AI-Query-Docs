"""
Database package: configuration, connection, models, and CRUD operations.

Import directly from submodules to avoid circular import issues:

    from database.models import Base, Document, Chunk
    from database.crud import (
        session_scope,
        create_document, get_document, list_documents, delete_document,
        create_chunk, get_chunk, list_chunks_for_document,
        delete_chunks_for_document,
    )
    from database.connection import get_engine, get_session_factory, test_connection
"""
