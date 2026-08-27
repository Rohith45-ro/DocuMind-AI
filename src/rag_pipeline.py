from typing import List, Tuple
from langchain_core.documents import Document

from src.retriever import retrieve_documents_with_scores
from src.llm import generate_answer


def build_context(documents: List[Document]) -> str:
    context_parts = []

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", "N/A")

        context_parts.append(
            f"""
SOURCE {index}
File: {source}
Page: {page}

Content:
{document.page_content}
"""
        )

    return "\n".join(context_parts)


def generate_rag_response(
    vector_store,
    question: str,
    k: int = 4,
    conversation_history: str = "",
    language: str = "English",
) -> Tuple[str, List[Document]]:
    scored_documents = retrieve_documents_with_scores(vector_store, question, k)
    documents = []
    for document, score in scored_documents:
        document.metadata["relevance_score"] = round(float(score), 4)
        documents.append(document)

    if not documents:
        return (
            "No relevant information was found in the uploaded documents.",
            [],
        )

    context = build_context(documents)
    answer = generate_answer(
        question,
        context,
        conversation_history=conversation_history,
        language=language,
    )

    return answer, documents
