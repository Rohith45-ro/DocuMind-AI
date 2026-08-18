from typing import List, Tuple
from langchain_core.documents import Document

from src.retriever import retrieve_documents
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
) -> Tuple[str, List[Document]]:
    documents = retrieve_documents(vector_store, question, k)

    if not documents:
        return (
            "No relevant information was found in the uploaded documents.",
            [],
        )

    context = build_context(documents)
    answer = generate_answer(question, context)

    return answer, documents
