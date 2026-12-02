"""
LLM package — answer generation for AI QueryDocs.

Usage::

    from retrieval.service import RetrievalResult
    from llm.service import AnswerService, AnswerResult

    svc = AnswerService()
    result = svc.answer("What is gradient descent?", retrieved_chunks)
    print(result.answer_text)
    for src in result.sources:
        print(src)
"""
