from src.llm import generate_text
from src.rag_pipeline import build_context
from src.retriever import retrieve_documents


def summarize_document(vector_store, detail: str = "Short Summary", k: int = 8, language: str = "English") -> str:
    documents = retrieve_documents(vector_store, "summarize the uploaded document", k)
    if not documents:
        raise ValueError("Process at least one document before creating a summary.")
    length = "about 1 paragraph" if detail == "Short Summary" else "several detailed paragraphs"
    prompt = f"""Summarize ONLY the document context below. Write in {language}.
Provide these headings exactly: Short Summary, Detailed Summary, Key Points, Main Topics.
The {detail.lower()} should be {length}. Use bullet points for Key Points and Main Topics.
Do not use outside knowledge or invent facts.

DOCUMENT CONTEXT:
{build_context(documents)}"""
    return generate_text(prompt, max_output_tokens=1800)