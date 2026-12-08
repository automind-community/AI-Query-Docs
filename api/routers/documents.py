from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, Path, UploadFile

from api.dependencies import DocumentStoreDep, SettingsDep
from api.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentRecord,
    ErrorResponse,
    UploadResponse,
)
from api.services.pipeline import delete_document_vectors, ingest_document
from api.services.storage import DocumentConflictError
from api.services.validation import validate_upload

router = APIRouter(tags=["Documents"])


def error_response(description: str, detail: str) -> dict:
    return {
        "description": description,
        "model": ErrorResponse,
        "content": {"application/json": {"example": {"detail": detail}}},
    }


@router.post(
    "/upload",
    status_code=201,
    # form_limits enforces max_files=1 and max_fields=0 during multipart parsing,
    # inside Starlette's MultiPartParser before any file data is written to disk.
    # Requires FastAPI >=0.165.0 (upgraded from 0.115.x to support this feature).
    form_limits={"max_files": 1, "max_fields": 0},
    responses={
        400: error_response("Invalid filename, format or contents.", "The file is empty."),
        409: error_response("Filename conflict.", "A document with this filename already exists."),
        413: error_response("Upload exceeds the size limit.", "File exceeds the 10 MB limit."),
    },
)
def upload_document(
    file: Annotated[UploadFile, File(description="A PDF or UTF-8 TXT document.")],
    settings: SettingsDep,
    store: DocumentStoreDep,
) -> UploadResponse:
    """Store one PDF or UTF-8 TXT file (default limit 10 MB). Filenames must be unique
    ignoring case. Scanned PDFs/OCR are not supported for text extraction. When the
    database is configured, the document is also indexed for question answering;
    extraction failures are reported as invalid contents (400), while indexing
    infrastructure failures leave the document stored with status "failed".
    """
    from extraction.extractor import ExtractionError

    upload = validate_upload(file, settings)
    doc_id = uuid4()

    # --- Index the document for retrieval (vector store) ---
    # ingest_document is a no-op returning status="skipped" when the
    # database is not configured, so mock-mode behaviour is unchanged.
    ingest = ingest_document(
        doc_id, upload.filename, upload.file_type, upload.raw_bytes
    )

    if ingest.status == "failed" and ingest.reason.startswith("Extraction failed"):
        # Unusable contents (scanned PDF, undecodable text) — nothing was
        # stored in the database; reject the upload outright.
        raise HTTPException(400, "The file could not be read as text. "
                                 "Scanned PDFs are not supported.")

    # --- Store the record and raw bytes ---
    status = "stored_mock" if ingest.status == "skipped" else ingest.status
    record = DocumentRecord(
        doc_id=doc_id,
        filename=upload.filename,
        file_type=upload.file_type,
        size_bytes=len(upload.raw_bytes),
        uploaded_at=datetime.now(timezone.utc),
        status=status,
    )
    try:
        store.add(record, upload.raw_bytes)
    except DocumentConflictError as exc:
        # Roll back the freshly ingested vectors so the filename conflict
        # does not leave an orphaned document in the vector store.
        if ingest.status == "indexed":
            delete_document_vectors(doc_id)
        raise HTTPException(409, str(exc)) from exc

    message = "Document stored."
    if status == "indexed":
        message = f"Document stored and indexed ({ingest.n_chunks} chunks)."
    elif status == "failed":
        message = "Document stored, but indexing failed. It will not be searchable."
    return UploadResponse(document=record, message=message)


@router.get("/documents")
def list_documents(store: DocumentStoreDep) -> DocumentListResponse:
    """Return document metadata, newest upload first."""
    documents = store.list_all()
    return DocumentListResponse(documents=documents, total=len(documents))


@router.delete(
    "/documents/{doc_id:uuid}",
    responses={404: error_response("Unknown document ID.", "Document not found.")},
)
def delete_document(
    doc_id: Annotated[UUID, Path(description="Document ID returned by POST /upload.")],
    store: DocumentStoreDep,
) -> DeleteDocumentResponse:
    """Remove a stored document and release its filename for reuse. When the
    database is configured, the document's chunks and embeddings are removed
    as well (ON DELETE CASCADE)."""
    if not store.delete(doc_id):
        raise HTTPException(404, "Document not found.")
    # Best-effort vector cleanup; a document that was never indexed simply
    # returns False.  Errors must not fail the HTTP deletion — the record is
    # already gone from the store.
    try:
        delete_document_vectors(doc_id)
    except Exception:  # pragma: no cover - defensive
        pass
    return DeleteDocumentResponse(doc_id=doc_id, deleted=True, message="Document deleted.")
