from pathlib import Path
from typing import List

from langchain_core.documents import Document
from pypdf import PdfReader
from docx import Document as DocxDocument

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def load_pdf(file_path: str) -> List[Document]:
    reader = PdfReader(file_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": Path(file_path).name,
                        "page": page_number,
                        "file_type": "pdf",
                    },
                )
            )
    return documents


def load_docx(file_path: str) -> List[Document]:
    doc = DocxDocument(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs)

    if not text.strip():
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": Path(file_path).name,
                "page": 1,
                "file_type": "docx",
            },
        )
    ]


def load_txt(file_path: str) -> List[Document]:
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    if not text.strip():
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": Path(file_path).name,
                "page": 1,
                "file_type": "txt",
            },
        )
    ]


def load_document(file_path: str) -> List[Document]:
    extension = Path(file_path).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension}. Supported types: PDF, DOCX, TXT."
        )

    if extension == ".pdf":
        return load_pdf(file_path)
    if extension == ".docx":
        return load_docx(file_path)
    return load_txt(file_path)
