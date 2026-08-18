# DocuMind AI

**A Context-Aware Intelligent Document Assistant Using Python and Retrieval-Augmented Generation**

## Features

- PDF, DOCX and TXT upload
- Text extraction
- Text chunking
- Hugging Face embeddings
- FAISS vector search
- Gemini-powered answers
- Source/retrieved chunk display
- Streamlit chat interface

## Setup

### 1. Create virtual environment

```powershell
python -m venv .venv
```

### 2. Activate it

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install packages

```powershell
pip install -r requirements.txt
```

### 4. Create `.env`

Copy `.env.example` to `.env` and add your Gemini API key:

```text
GEMINI_API_KEY=your_key_here
```

### 5. Run

```powershell
streamlit run app.py
```

## RAG workflow

Document → Text Extraction → Chunking → Embeddings → FAISS → Retrieval → Gemini → Answer + Sources
