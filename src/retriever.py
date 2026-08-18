from typing import List
from langchain_core.documents import Document


def retrieve_documents(vector_store, query: str, k: int = 4) -> List[Document]:
    if vector_store is None:
        return []

    return vector_store.similarity_search(query, k=k)
