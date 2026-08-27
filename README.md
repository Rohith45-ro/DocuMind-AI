# DocuMind AI

**An Intelligent Multimodal Document Assistant for Question Answering, Summarization and Knowledge Assessment Using Retrieval-Augmented Generation**

## Features

- PDF, DOCX and TXT upload
- Text extraction
- Text chunking
- Hugging Face embeddings
- FAISS vector search
- Gemini-powered answers
- Source/retrieved chunk display
- Streamlit chat interface with limited conversation memory
- Short and detailed document summaries
- Document-grounded multiple-choice quizzes
- English, Telugu, and Hindi answer prompts
- WAV speech input, AI voice answers, and PDF reports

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

Voice transcription accepts WAV recordings and uses Google's speech recognition service. Text-to-speech uses gTTS, so both voice features need network access. The Gemini key is loaded from `GEMINI_API_KEY` in `.env` and is never hardcoded.

Use the sidebar navigation to open Home / Chat, Document Summary, Quiz, or RAG Knowledge. Summaries and quizzes are generated only from retrieved document chunks, and chat passes the six most recent messages to Gemini.

## RAG workflow

Document → Text Extraction → Chunking → Embeddings → FAISS → Retrieval → Gemini → Answer + Sources
