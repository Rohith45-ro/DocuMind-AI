import streamlit as st

from src.document_loader import load_document
from src.text_splitter import split_documents
from src.vector_store import create_vector_store, load_vector_store
from src.rag_pipeline import generate_rag_response
from src.utils import save_uploaded_file, clear_documents, clear_vectorstore, create_directories

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
)

create_directories()

if "vector_store" not in st.session_state:
    st.session_state.vector_store = load_vector_store()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown(
    """
    <style>
    .main-title { font-size: 42px; font-weight: 700; margin-bottom: 5px; }
    .subtitle { font-size: 18px; color: #666; margin-bottom: 25px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">📚 DocuMind AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">A Context-Aware Intelligent Document Assistant Using Retrieval-Augmented Generation</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Document Management")

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    st.divider()

    chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk Overlap", 50, 500, 200, 50)
    top_k = st.slider("Retrieved Chunks", 1, 8, 4)

    st.divider()

    if st.button("🔄 Process Documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one document.")
        else:
            try:
                all_documents = []
                progress = st.progress(0)

                for index, uploaded_file in enumerate(uploaded_files):
                    file_path = save_uploaded_file(uploaded_file)
                    documents = load_document(file_path)
                    all_documents.extend(documents)
                    progress.progress((index + 1) / len(uploaded_files))

                if not all_documents:
                    st.error("No readable text was found in the uploaded documents.")
                else:
                    chunks = split_documents(
                        all_documents,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )

                    with st.spinner("Creating embeddings and FAISS index..."):
                        st.session_state.vector_store = create_vector_store(chunks)

                    st.success(
                        f"Processed {len(uploaded_files)} document(s) and created {len(chunks)} chunks."
                    )
            except Exception as error:
                st.error(f"Processing failed: {error}")

    if st.button("🗑️ Clear Documents", use_container_width=True):
        clear_documents()
        clear_vectorstore()
        st.session_state.vector_store = None
        st.session_state.messages = []
        st.success("Documents and vector database cleared.")
        st.rerun()

    st.info("Supported files: PDF, DOCX and TXT")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📄 View Sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"**File:** {source['source']}  \n"
                        f"**Page:** {source['page']}  \n\n"
                        f"**Retrieved Content:**  \n{source['content']}"
                    )
                    st.divider()

question = st.chat_input("Ask a question about your documents...")

if question:
    if st.session_state.vector_store is None:
        st.warning("Please upload and process documents first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                answer, documents = generate_rag_response(
                    st.session_state.vector_store,
                    question,
                    top_k,
                )

                st.markdown(answer)

                sources = [
                    {
                        "source": document.metadata.get("source", "Unknown"),
                        "page": document.metadata.get("page", "N/A"),
                        "content": document.page_content,
                    }
                    for document in documents
                ]

                if sources:
                    with st.expander("📄 View Sources"):
                        for source in sources:
                            st.markdown(
                                f"**File:** {source['source']}  \n"
                                f"**Page:** {source['page']}  \n\n"
                                f"**Retrieved Content:**  \n{source['content']}"
                            )
                            st.divider()

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )

            except Exception as error:
                error_message = f"Something went wrong: {error}"
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message}
                )
