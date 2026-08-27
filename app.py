import streamlit as st

from src.document_loader import load_document
from src.quiz_generator import generate_quiz
from src.rag_pipeline import generate_rag_response
from src.report_generator import create_report
from src.speech_to_text import transcribe_audio
from src.summarizer import summarize_document
from src.suggestions import DEFAULT_SUGGESTIONS, generate_suggestions
from src.text_splitter import split_documents
from src.text_to_speech import synthesize_speech
from src.utils import clear_documents, clear_vectorstore, create_directories, recent_conversation, save_uploaded_file, timestamp
from src.vector_store import create_vector_store, load_vector_store


st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")
create_directories()


def initialize_state():
    defaults = {
        "vector_store": load_vector_store(),
        "messages": [],
        "summary": "",
        "quiz": None,
        "quiz_result": None,
        "suggestions": DEFAULT_SUGGESTIONS,
        "pending_question": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def source_records(documents):
    return [
        {
            "source": document.metadata.get("source", "Unknown"),
            "page": document.metadata.get("page", "N/A"),
            "score": document.metadata.get("relevance_score", "N/A"),
            "content": document.page_content,
        }
        for document in documents
    ]


def show_sources(sources):
    if not sources:
        return
    with st.expander("📄 View Sources"):
        for source in sources:
            st.markdown(
                f"**Document:** {source['source']}  |  **Page:** {source['page']}  |  **Distance:** {source['score']}"
            )
            st.caption(source["content"])
            st.divider()


initialize_state()
st.markdown(
    """<style>
    .main-title { font-size: 2.6rem; font-weight: 750; margin-bottom: 0; }
    .subtitle { color: #64748b; margin-bottom: 1.2rem; }
    </style>""",
    unsafe_allow_html=True,
)
st.markdown('<div class="main-title">📚 DocuMind AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">An intelligent multimodal document assistant for answers, summaries, and knowledge assessment.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Settings")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT files", type=["pdf", "docx", "txt"], accept_multiple_files=True
    )
    language = st.selectbox("Answer language", ["English", "Telugu", "Hindi"])
    chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk Overlap", 50, 500, 200, 50)
    top_k = st.slider("Retrieved Chunks", 1, 8, 4)

    if st.button("🔄 Process Documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one document.")
        else:
            try:
                all_documents = []
                progress = st.progress(0)
                for index, uploaded_file in enumerate(uploaded_files):
                    file_path = save_uploaded_file(uploaded_file)
                    all_documents.extend(load_document(file_path))
                    progress.progress((index + 1) / len(uploaded_files))
                if not all_documents:
                    st.error("No readable text was found in the uploaded documents.")
                else:
                    chunks = split_documents(all_documents, chunk_size, chunk_overlap)
                    with st.spinner("Creating embeddings and FAISS index..."):
                        st.session_state.vector_store = create_vector_store(chunks)
                    st.session_state.suggestions = generate_suggestions(st.session_state.vector_store, language)
                    st.success(f"Processed {len(uploaded_files)} file(s) into {len(chunks)} chunks.")
            except Exception as error:
                st.error(f"Processing failed: {error}")

    if st.button("🗑️ Clear Documents", use_container_width=True):
        clear_documents()
        clear_vectorstore()
        st.session_state.vector_store = None
        st.session_state.summary = ""
        st.session_state.quiz = None
        st.session_state.quiz_result = None
        st.success("Documents and vector database cleared.")
        st.rerun()

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Gemini API keys are loaded from .env.")

section = st.sidebar.radio("Navigate", ["🏠 Home / Chat", "📄 Document Summary", "🎯 Quiz", "📊 RAG Knowledge"])
vector_store = st.session_state.vector_store

if section == "🏠 Home / Chat":
    st.subheader("Ask your documents")
    if vector_store is not None:
        st.markdown("**Suggested questions**")
        columns = st.columns(min(3, len(st.session_state.suggestions)))
        for index, suggestion in enumerate(st.session_state.suggestions):
            if columns[index % len(columns)].button(suggestion, key=f"suggestion_{index}"):
                st.session_state.pending_question = suggestion
                st.rerun()

    audio_input = getattr(st, "audio_input", None)
    if audio_input:
        recorded = audio_input("🎙️ Record a question")
        if recorded:
            try:
                st.session_state.pending_question = transcribe_audio(recorded.getvalue())
                st.rerun()
            except Exception as error:
                st.error(f"Voice transcription failed: {error}")
    uploaded_audio = st.file_uploader("Or upload a WAV recording", type=["wav"], key="voice_upload")
    if uploaded_audio and st.button("Transcribe recording"):
        try:
            st.session_state.pending_question = transcribe_audio(uploaded_audio.getvalue())
            st.rerun()
        except Exception as error:
            st.error(f"Voice transcription failed: {error}")

    question = st.chat_input("Ask a question about your documents...", key="question_input")
    question = question or st.session_state.pop("pending_question", "")
    for message_index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                show_sources(message.get("sources", []))
                if message.get("audio"):
                    st.audio(message["audio"], format="audio/mp3")
                elif st.button("🔊 Listen to Answer", key=f"listen_{message_index}"):
                    try:
                        message["audio"] = synthesize_speech(message["content"], language)
                        st.audio(message["audio"], format="audio/mp3")
                    except Exception as error:
                        st.warning(f"Text-to-speech failed: {error}")

    if question:
        if vector_store is None:
            st.warning("Please upload and process documents first.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Searching documents and generating answer..."):
                        answer, documents = generate_rag_response(
                            vector_store, question, top_k,
                            recent_conversation(st.session_state.messages[:-1]), language
                        )
                    st.markdown(answer)
                    sources = source_records(documents)
                    show_sources(sources)
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources, "audio": None})
                except Exception as error:
                    error_message = f"Something went wrong: {error}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message, "sources": []})

elif section == "📄 Document Summary":
    st.subheader("📄 Document Summary")
    detail = st.radio("Summary style", ["Short Summary", "Detailed Summary"], horizontal=True)
    if st.button("Generate Summary", type="primary"):
        try:
            with st.spinner("Generating a document-grounded summary..."):
                st.session_state.summary = summarize_document(vector_store, detail, language=language)
        except Exception as error:
            st.error(str(error))
    if st.session_state.summary:
        st.markdown(st.session_state.summary)

elif section == "🎯 Quiz":
    st.subheader("🎯 Knowledge Assessment")
    count = st.radio("Number of questions", [5, 10], horizontal=True)
    if st.button("Generate Quiz", type="primary"):
        try:
            with st.spinner("Creating document-grounded questions..."):
                st.session_state.quiz = generate_quiz(vector_store, count, language)
                st.session_state.quiz_result = None
        except Exception as error:
            st.error(str(error))
    quiz = st.session_state.quiz
    if quiz:
        with st.form("quiz_form"):
            answers = []
            for index, item in enumerate(quiz["questions"]):
                answers.append(st.radio(f"{index + 1}. {item['question']}", list(item["options"]), format_func=lambda key, item=item: f"{key}. {item['options'][key]}"))
            if st.form_submit_button("Submit Quiz"):
                score = sum(answer == item["answer"] for answer, item in zip(answers, quiz["questions"]))
                st.session_state.quiz_result = {"score": score, "total": len(answers), "answers": answers}
        if st.session_state.quiz_result:
            result = st.session_state.quiz_result
            st.success(f"Score: {result['score']} / {result['total']}")
            for index, item in enumerate(quiz["questions"]):
                status = "Correct" if result["answers"][index] == item["answer"] else "Incorrect"
                st.write(f"{index + 1}. {status}. Correct answer: {item['answer']}. {item['explanation']}")

elif section == "📊 RAG Knowledge":
    st.subheader("📊 Retrieved Knowledge")
    st.write("Each answer uses the highest-ranked chunks returned by FAISS. Lower distance generally indicates a closer match.")
    for message in reversed(st.session_state.messages):
        if message["role"] == "assistant":
            show_sources(message.get("sources", []))
            break
    else:
        st.info("Ask a question to inspect retrieved chunks here.")

st.divider()
report = create_report(st.session_state.summary, st.session_state.messages, st.session_state.quiz_result)
st.download_button(
    "📥 Download Report", report,
    file_name=f"documind_report_{timestamp().replace(':', '-')}.pdf",
    mime="application/pdf",
)
