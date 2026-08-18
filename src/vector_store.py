import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from src.embeddings import get_embeddings

VECTORSTORE_PATH = "vectorstore/faiss_index"


def create_vector_store(documents: list[Document]):
    if not documents:
        raise ValueError("No document chunks were provided.")

    vector_store = FAISS.from_documents(documents, get_embeddings())
    os.makedirs("vectorstore", exist_ok=True)
    vector_store.save_local(VECTORSTORE_PATH)
    return vector_store


def load_vector_store():
    if not os.path.exists(VECTORSTORE_PATH):
        return None

    return FAISS.load_local(
        VECTORSTORE_PATH,
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
