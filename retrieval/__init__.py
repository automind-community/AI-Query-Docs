"""
Retrieval package — semantic search for AI QueryDocs.

Provides a single entry-point:

    from retrieval.service import RetrievalService, RetrievalResult

    svc = RetrievalService()
    results = svc.retrieve("What is the capital of France?", top_k=5)
    for r in results:
        print(r.score, r.chunk_text, r.filename)
"""
