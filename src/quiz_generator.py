import json
from typing import Any

from src.llm import generate_text
from src.rag_pipeline import build_context
from src.retriever import retrieve_documents


def _extract_json(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("The AI returned invalid quiz JSON.")
    result = json.loads(text[start : end + 1])
    questions = result.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("The AI returned an empty quiz.")
    for item in questions:
        if not all(key in item for key in ("question", "options", "answer", "explanation")):
            raise ValueError("A quiz question is missing required fields.")
        if set(item["options"]) != {"A", "B", "C", "D"}:
            raise ValueError("Each quiz question must have options A-D.")
        if item["answer"] not in {"A", "B", "C", "D"}:
            raise ValueError("A quiz answer must be A, B, C, or D.")
    return result


def generate_quiz(vector_store, question_count: int = 5, language: str = "English") -> dict[str, Any]:
    documents = retrieve_documents(vector_store, "important facts and concepts", 10)
    if not documents:
        raise ValueError("Process at least one document before generating a quiz.")
    prompt = f"""Create exactly {question_count} multiple-choice questions using ONLY this document context.
Write questions in {language}. Return JSON only, with this schema:
{{"questions":[{{"question":"...","options":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"A","explanation":"..."}}]}}
Do not add markdown fences or outside knowledge.

DOCUMENT CONTEXT:
{build_context(documents)}"""
    return _extract_json(generate_text(prompt, max_output_tokens=2200))