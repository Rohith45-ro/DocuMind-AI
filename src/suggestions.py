from src.llm import generate_text
from src.rag_pipeline import build_context
from src.retriever import retrieve_documents


DEFAULT_SUGGESTIONS = [
    "What is this document about?",
    "What are the main topics?",
    "What are the important points?",
    "Give me a summary of this document.",
    "What are the important rules mentioned?",
]


def generate_suggestions(vector_store, language: str = "English") -> list[str]:
    if vector_store is None:
        return []
    try:
        docs = retrieve_documents(vector_store, "main topics and important rules", 4)
        text = generate_text(
            f"Suggest 5 concise questions in {language} based ONLY on this context. Return one question per line.\n{build_context(docs)}",
            max_output_tokens=400,
        )
        suggestions = [line.strip(" -*\t") for line in text.splitlines() if "?" in line]
        return suggestions[:5] or DEFAULT_SUGGESTIONS
    except Exception:
        return DEFAULT_SUGGESTIONS