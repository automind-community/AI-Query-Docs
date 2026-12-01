"""
Embedding service for AI-Query-Docs.

Wraps sentence-transformers/all-MiniLM-L6-v2 to produce 384-dimensional
float32 vectors.  No external API key is required.

Design decisions:
- The model is loaded lazily (on first call) and cached as a class-level
  singleton so that the ~80 MB weights are only loaded once per process.
- Both single-text and batch methods are provided.
- Dimension is validated on every call so that a misconfigured model is
  caught immediately rather than silently writing bad vectors to the DB.
- Empty / whitespace-only text raises ValueError before the model is called.
- The service has no knowledge of the database; callers pass embeddings to
  crud.create_chunk() or crud.set_chunk_embedding() themselves.

Usage::

    from embeddings.service import EmbeddingService

    svc = EmbeddingService()

    # Single text
    vector: list[float] = svc.embed_one("Introduction to neural networks")

    # Batch (more efficient for many chunks)
    vectors: list[list[float]] = svc.embed_batch([
        "Chapter 1 text ...",
        "Chapter 2 text ...",
    ])
"""

from __future__ import annotations

import logging

# Import SentenceTransformer at module level so unittest.mock.patch can find
# it.  The actual heavy model weights are NOT loaded at import time — loading
# only happens inside _get_model() when encode() is first called.
try:
    from sentence_transformers import SentenceTransformer
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "sentence-transformers is required for the embedding service. "
        "Run: pip install sentence-transformers>=3.0"
    ) from _err

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — agreed by the team, do not change without Team Lead approval.
# ---------------------------------------------------------------------------

MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384


# ---------------------------------------------------------------------------
# EmbeddingService
# ---------------------------------------------------------------------------

class EmbeddingService:
    """
    Generates 384-dimensional text embeddings using all-MiniLM-L6-v2.

    The underlying SentenceTransformer model is loaded lazily on the first
    call and cached for the lifetime of the instance.

    Attributes:
        model_name:    The HuggingFace model identifier.
        expected_dim:  Expected output dimension (384).  Every generated
                       vector is validated against this value.

    Example::

        svc = EmbeddingService()
        vec = svc.embed_one("some text")   # list[float] of length 384
    """

    # Class-level cache: shared across all instances in the same process.
    _cached_model: SentenceTransformer | None = None

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        expected_dim: int = EMBEDDING_DIM,
    ) -> None:
        self.model_name = model_name
        self.expected_dim = expected_dim

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_model(self) -> "SentenceTransformer":
        """Return the cached model, loading it on first access."""
        if EmbeddingService._cached_model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            EmbeddingService._cached_model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded.")
        return EmbeddingService._cached_model

    def _validate_dim(self, vector: list[float], context: str = "") -> None:
        """
        Raise ValueError if the vector length does not match expected_dim.

        Args:
            vector:   The embedding to validate.
            context:  Optional label for the error message (e.g. the text
                      snippet) to aid debugging.
        """
        actual = len(vector)
        if actual != self.expected_dim:
            snippet = f" (context: {context[:60]!r})" if context else ""
            raise ValueError(
                f"Embedding dimension mismatch{snippet}: "
                f"expected {self.expected_dim}, got {actual}. "
                f"Model '{self.model_name}' may have changed."
            )

    @staticmethod
    def _check_text(text: str) -> None:
        """Raise ValueError for empty or whitespace-only input."""
        if not isinstance(text, str):
            raise TypeError(
                f"Expected a str for embedding, got {type(text).__name__!r}."
            )
        if not text.strip():
            raise ValueError(
                "Cannot embed empty or whitespace-only text. "
                "Ensure chunks contain actual content before embedding."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_one(self, text: str) -> list[float]:
        """
        Embed a single piece of text and return a 384-dim float list.

        Args:
            text: The text to embed.  Must be non-empty.

        Returns:
            A ``list[float]`` of length 384.

        Raises:
            TypeError:  If ``text`` is not a string.
            ValueError: If ``text`` is empty/whitespace, or if the model
                        returns an unexpected dimension.
        """
        self._check_text(text)
        model = self._get_model()
        raw = model.encode(text, convert_to_numpy=True)
        vector: list[float] = raw.tolist()
        self._validate_dim(vector, context=text)
        return vector

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> list[list[float]]:
        """
        Embed a list of texts and return a list of 384-dim float vectors.

        More efficient than calling ``embed_one`` in a loop because
        SentenceTransformer parallelises the encoding internally.

        Args:
            texts:         Non-empty list of non-empty strings.
            batch_size:    Number of texts to encode per forward pass.
                           Default 64 works well on CPU; increase for GPU.
            show_progress: Show a tqdm progress bar (useful for large batches).

        Returns:
            A ``list[list[float]]`` with the same length as ``texts``.
            Each inner list has 384 elements.

        Raises:
            ValueError: If ``texts`` is empty, any element is empty/whitespace,
                        or any returned vector has the wrong dimension.
        """
        if not texts:
            raise ValueError("texts must be a non-empty list.")

        for i, text in enumerate(texts):
            try:
                self._check_text(text)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid text at index {i}: {exc}") from exc

        model = self._get_model()
        raw_matrix = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

        vectors: list[list[float]] = []
        for i, raw in enumerate(raw_matrix):
            vec = raw.tolist()
            try:
                self._validate_dim(vec, context=texts[i])
            except ValueError as exc:
                raise ValueError(f"Dimension error at index {i}: {exc}") from exc
            vectors.append(vec)

        return vectors

    def embed_chunks(
        self,
        chunks: list[dict],
        text_key: str = "text",
        batch_size: int = 64,
    ) -> list[dict]:
        """
        Convenience method: embed a list of chunk dicts and attach vectors.

        Each dict in ``chunks`` must have a ``text_key`` field (default
        ``"text"``).  Returns the same list with an ``"embedding"`` key
        added to every dict.  Original dicts are not mutated — copies are
        returned.

        Args:
            chunks:     List of chunk dicts, each containing at least
                        ``{text_key: str}``.
            text_key:   Dict key that holds the text to embed.
            batch_size: Passed through to ``embed_batch``.

        Returns:
            New list of dicts, each a copy of the input dict with an
            ``"embedding": list[float]`` key added.

        Raises:
            KeyError:   If any dict is missing ``text_key``.
            ValueError: If any text value fails validation.
        """
        if not chunks:
            return []

        texts: list[str] = []
        for i, chunk in enumerate(chunks):
            if text_key not in chunk:
                raise KeyError(
                    f"Chunk at index {i} has no {text_key!r} key. "
                    f"Available keys: {list(chunk.keys())}"
                )
            texts.append(chunk[text_key])

        vectors = self.embed_batch(texts, batch_size=batch_size)

        return [{**chunk, "embedding": vec} for chunk, vec in zip(chunks, vectors)]
