"""
Embeddings package.

Provides a reusable service for generating text embeddings using the
team-agreed model: sentence-transformers/all-MiniLM-L6-v2 (384 dims).

Usage::

    from embeddings.service import EmbeddingService

    svc = EmbeddingService()
    vector = svc.embed_one("Introduction to neural networks")
    vectors = svc.embed_batch(["chunk one", "chunk two", "chunk three"])
"""
