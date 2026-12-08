"""
RAGQAService — the real question-answering service for Day 5.

Orchestrates the full retrieve-then-generate path:

    1.  Open a database session.
    2.  Retrieve the top-k chunks most similar to the question using the
        existing :class:`~retrieval.service.RetrievalService`.
    3.  Apply a configurable ``min_score`` threshold.
        • If nothing passes → return a structured "Not found" response
          (no LLM call; no invented citations; no Groq quota used).
        • If relevant chunks exist → call :class:`~llm.service.AnswerService`
          with those chunks, then map the citations to ``SourceItem`` objects.
    4.  Return an :class:`~api.schemas.AskResponse`.

Design constraints
------------------
- Implements the existing ``QAService`` Protocol so it can be swapped into
  ``create_app`` without changing any routes.
- Page numbers, filenames and document IDs come exclusively from the database
  records carried by ``RetrievalResult`` / ``Citation`` objects — the LLM
  never generates or guesses any of these.
- ``GROQ_API_KEY`` and ``DATABASE_URL`` must both be configured; failures are
  raised immediately so misconfiguration is loud, not silent.

Not-found behaviour
-------------------
When ``retrieve()`` returns an empty list (no chunks, or all chunks below
``min_score``), the service returns::

    AskResponse(
        answer="The answer to your question could not be found in the "
               "provided documents.",
        sources=[],
    )

No LLM is involved; no sources are fabricated.
"""

from __future__ import annotations

import logging

from api.config import Settings
from api.schemas import AskResponse, SourceItem
from api.services.qa import QAService

logger = logging.getLogger(__name__)

NOT_FOUND_ANSWER = (
    "The answer to your question could not be found in the provided documents."
)


class RAGQAService:
    """
    Production QA service: vector retrieval → relevance gate → LLM answer.

    Args:
        settings:  :class:`~api.config.Settings` instance.  Used to read
                   ``RETRIEVAL_TOP_K``, ``RETRIEVAL_MIN_SCORE``, and
                   ``GROQ_API_KEY`` / ``GROQ_MODEL``.

    The service lazily imports ``RetrievalService``, ``AnswerService`` and
    ``session_scope`` so that modules with heavy dependencies (sentence-
    transformers, groq) are not loaded unless the service is actually used.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # Lazy — populated on first call to answer().
        self._retriever = None
        self._llm = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_retriever(self):
        if self._retriever is None:
            from retrieval.service import RetrievalService
            self._retriever = RetrievalService(
                default_top_k=self._settings.RETRIEVAL_TOP_K,
            )
        return self._retriever

    def _get_llm(self):
        if self._llm is None:
            from llm.service import AnswerService
            self._llm = AnswerService()
        return self._llm

    @staticmethod
    def _not_found_response() -> AskResponse:
        """Return the canonical not-found response (no sources, no LLM)."""
        return AskResponse(answer=NOT_FOUND_ANSWER, sources=[])

    @staticmethod
    def _citations_to_sources(result) -> list[SourceItem]:
        """
        Convert :class:`~llm.citations.Citation` objects → ``SourceItem``s.

        ``SourceItem.page`` is ``int ge=1`` required.  Any citation without a
        page number (``page_number is None``) is excluded rather than
        fabricating a value — the information simply is not available.
        """
        sources: list[SourceItem] = []
        for citation in result.citations:
            if citation.page_number is None:
                # Page is required by the schema; skip rather than invent.
                logger.debug(
                    "Skipping citation for %s — page_number is None.",
                    citation.filename,
                )
                continue
            sources.append(
                SourceItem(
                    doc=citation.filename,
                    page=citation.page_number,
                    snippet=citation.combined_snippet[:200],
                )
            )
        return sources

    # ------------------------------------------------------------------
    # QAService protocol
    # ------------------------------------------------------------------

    def answer(self, question: str) -> AskResponse:
        """
        Answer *question* by searching the document store.

        1. Open a DB session via ``session_scope`` from ``database.crud``.
        2. Retrieve top-k chunks, filtered by ``RETRIEVAL_MIN_SCORE``.
        3. If no chunk passes the threshold → return "not found" response.
        4. Otherwise call the LLM via ``AnswerService`` and map citations.

        Args:
            question: The stripped user question.  An empty string returns
                      the not-found response immediately.

        Returns:
            :class:`~api.schemas.AskResponse`
        """
        cleaned = (question or "").strip()
        if not cleaned:
            return self._not_found_response()

        retriever = self._get_retriever()
        min_score = self._settings.RETRIEVAL_MIN_SCORE
        top_k = self._settings.RETRIEVAL_TOP_K

        from database.crud import session_scope
        from fastapi import HTTPException

        with session_scope() as session:
            chunks = retriever.retrieve(
                cleaned,
                session,
                top_k=top_k,
                min_score=min_score,
            )

            if not chunks:
                # No chunk passed the relevance threshold.
                logger.info(
                    "No relevant chunks found for question (min_score=%.2f) — "
                    "returning not-found response.",
                    min_score,
                )
                return self._not_found_response()

            logger.info(
                "Retrieved %d relevant chunks (best score=%.3f) for question.",
                len(chunks),
                chunks[0].score,
            )

            llm = self._get_llm()
            try:
                result = llm.answer(cleaned, chunks)
            except ValueError as exc:
                # AnswerService raises ValueError when GROQ_API_KEY is absent.
                raise HTTPException(
                    503,
                    "Answer generation is not configured. "
                    "Set GROQ_API_KEY to enable LLM answers.",
                ) from exc

        answer_text = (result.answer_text or "").strip()
        if not answer_text:
            # LLM returned an empty answer — treat as not found rather than
            # passing an empty string to the response schema (min_length=1).
            logger.warning("LLM returned an empty answer — returning not-found.")
            return self._not_found_response()

        # Page numbers come from Citation.page_number (DB record) only.
        sources = self._citations_to_sources(result)

        return AskResponse(
            answer=answer_text,
            sources=sources,
        )
