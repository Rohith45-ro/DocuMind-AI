from typing import List, Tuple
from langchain_core.documents import Document


def retrieve_documents(vector_store, query: str, k: int = 4) -> List[Document]:
    if vector_store is None:
        return []

    return vector_store.similarity_search(query, k=k)


def retrieve_documents_with_scores(
    vector_store, query: str, k: int = 4
) -> List[Tuple[Document, float]]:
    """Return retrieved chunks with FAISS distance scores when available."""
    if vector_store is None:
        return []

    return vector_store.similarity_search_with_score(query, k=k)
