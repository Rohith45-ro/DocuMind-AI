from langchain_core.documents import Document
from src.text_splitter import split_documents


def test_document_chunking():
    document = Document(
        page_content=(
            "This is a sample document. "
            "It contains information about artificial intelligence and RAG."
        ),
        metadata={"source": "test.txt"},
    )

    chunks = split_documents(
        [document],
        chunk_size=50,
        chunk_overlap=10,
    )

    assert len(chunks) > 0


def test_chunk_metadata():
    document = Document(
        page_content="This is a test document.",
        metadata={"source": "test.txt"},
    )

    chunks = split_documents([document])

    assert "source" in chunks[0].metadata
    assert "chunk_id" in chunks[0].metadata
