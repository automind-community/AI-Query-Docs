"""FastAPI application factory and Uvicorn entry point."""

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import RequestResponseEndpoint

from api.config import Settings
from api.routers import documents, health, qa
from api.services.qa import MockQAService, QAService
from api.services.storage import DocumentStore, InMemoryDocumentStore


def _select_qa_service(settings: Settings) -> QAService:
    """
    Choose the QA service based on the ``QA_MODE`` setting.

    "auto" (default):
        Use the real RAG pipeline when both ``DATABASE_URL`` and
        ``GROQ_API_KEY`` are present in the supplied settings; otherwise
        fall back to the mock so the API still boots and health checks pass.
    "rag":
        Force the real pipeline.  Fails at question time (HTTP 503) if
        credentials are missing — misconfiguration is loud, not silent.
    "mock":
        Force the cited mock response (deterministic contract tests).

    Credentials are read from the ``settings`` object (populated by
    ``Settings.from_env()``) rather than directly from ``os.getenv()`` so
    that values supplied only in ``.env`` — without being exported to the
    process environment — are correctly detected.

    The RAG pipeline's not-found handling lives in
    :class:`api.services.rag.RAGQAService`: when no retrieved chunk meets
    ``RETRIEVAL_MIN_SCORE``, it returns a structured "Not found in the
    provided documents." response without calling the LLM.
    """
    mode = settings.QA_MODE.strip().lower()
    has_db = bool(settings.DATABASE_URL)
    has_groq = bool(settings.GROQ_API_KEY)

    if mode == "mock":
        return MockQAService()

    if mode == "rag" or (mode == "auto" and has_db and has_groq):
        # Imported lazily: pulls in sentence-transformers / SQLAlchemy only
        # when the real pipeline is actually selected.
        from api.services.rag import RAGQAService
        return RAGQAService(settings)

    if mode == "auto":
        return MockQAService()

    raise ValueError(
        f"QA_MODE must be 'auto', 'rag' or 'mock', got {settings.QA_MODE!r}."
    )


def create_app(
    *,
    settings: Settings | None = None,
    document_store: DocumentStore | None = None,
    qa_service: QAService | None = None,
) -> FastAPI:
    settings = settings if settings is not None else Settings.from_env()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Store PDF and TXT documents and ask questions with citations. "
        "The default services use process-local storage and return a mock answer.",
        openapi_tags=[
            {"name": "System", "description": "Service health and environment."},
            {"name": "Q&A", "description": "Questions, answers and source citations."},
            {"name": "Documents", "description": "Document uploads, inventory and deletion."},
        ],
    )
    app.state.settings = settings
    # TODO (Day 5 Backend Integration): Supply Muniba's Supabase DocumentStore here,
    # with durable file bytes, a unique filename key and vector cleanup on deletion.
    app.state.document_store = (
        document_store if document_store is not None else InMemoryDocumentStore()
    )
    app.state.qa_service = (
        qa_service if qa_service is not None else _select_qa_service(settings)
    )

    @app.middleware("http")
    async def json_upload_errors(request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        # max_body_size on include_router emits a plain-text 413 before routing;
        # convert it to JSON so all error responses share the same shape.
        content_type = response.headers.get("content-type", "")
        if response.status_code == 413 and content_type.startswith("text/plain"):
            return JSONResponse(
                {"detail": f"File exceeds the {settings.MAX_FILE_SIZE_MB} MB limit."},
                status_code=413,
            )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.include_router(health.router)
    app.include_router(qa.router)
    # max_body_size limits the total multipart body before it is buffered,
    # catching oversized uploads at the ASGI level.  The 64 KB headroom covers
    # multipart boundary framing and part headers on top of the raw file bytes.
    # Requires FastAPI >=0.165.0.
    app.include_router(documents.router, max_body_size=settings.max_file_size_bytes + 64 * 1024)
    return app


app = create_app()
