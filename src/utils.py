import os
import shutil
from datetime import datetime
from pathlib import Path

UPLOAD_DIRECTORY = Path("data/documents")


def create_directories():
    os.makedirs("data/documents", exist_ok=True)
    os.makedirs("vectorstore", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("audio", exist_ok=True)


def save_uploaded_file(uploaded_file):
    create_directories()
    file_path = UPLOAD_DIRECTORY / uploaded_file.name

    with open(file_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    return str(file_path)


def clear_documents():
    if UPLOAD_DIRECTORY.exists():
        for item in UPLOAD_DIRECTORY.iterdir():
            if item.is_file():
                item.unlink()


def clear_vectorstore():
    vectorstore_path = Path("vectorstore")

    if vectorstore_path.exists():
        shutil.rmtree(vectorstore_path)

    vectorstore_path.mkdir(parents=True, exist_ok=True)


def recent_conversation(messages, limit: int = 6) -> str:
    selected = messages[-limit:]
    return "\n".join(
        f"{message['role'].title()}: {message['content']}" for message in selected
    )


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")
