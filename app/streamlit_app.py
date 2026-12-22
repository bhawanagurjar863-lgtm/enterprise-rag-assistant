
import os
import tempfile
import streamlit as st

from pdf_reader import read_pdf_pages
from text_chunker import chunk_pages
from embeddings import EmbeddingModel
from vector_store import VectorStore
from llm import LLM


# Page configuration
st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Enterprise RAG Assistant")
st.caption(
    "An AI-powered document assistant using "
    "semantic search and retrieval-augmented generation."
)


# Session state
defaults = {
    "ready": False,
    "chunks": [],
    "documents": [],
    "vector_store": None,
    "embedding_model": None,
    "llm": None,
    "chat_history": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# Sidebar
with st.sidebar:
    st.header("📁 Document Library")

    uploaded_files = st.file_uploader(
        "Upload company PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process Documents",
        type="primary",
        use_container_width=True
    )

    st.divider()

    if st.session_state.ready:
        st.subheader("Document Inventory")

        for document in st.session_state.documents:
            st.write(
                f"📄 {document['name']} "
                f"({document['pages']} pages)"
            )

        st.metric(
            "Total documents",
            len(st.session_state.documents)
        )

        st.metric(
            "Total text chunks",
            len(st.session_state.chunks)
        )


# Document processing
if process_button:

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")

    else:
        all_pages = []
        documents = []

        with st.spinner("Reading PDF documents..."):

            for uploaded_file in uploaded_files:
                temp_path = None

                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".pdf",
                        delete=False
                    ) as temp_file:

                        temp_file.write(
                            uploaded_file.getvalue()
                        )

                        temp_path = temp_file.name

                    pages = read_pdf_pages(temp_path)

                    if pages:
                        documents.append({
                            "name": uploaded_file.name,
                            "pages": len(pages)
                        })

                    for page in pages:
                        page["source"] = uploaded_file.name
                        all_pages.append(page)

                except Exception as error:
                    st.error(
                        f"Could not process "
                        f"{uploaded_file.name}: {error}"
                    )

                finally:
                    if (
                        temp_path
                        and os.path.exists(temp_path)
                    ):
                        os.remove(temp_path)

        if not all_pages:
            st.error("No readable PDF content was found.")

        else:
            try:
                with st.spinner("Creating document embeddings..."):

                    chunks = chunk_pages(
                        all_pages,
                        chunk_size=100,
                        overlap=20
                    )

                    chunk_texts = [
                        chunk["text"] for chunk in chunks
                    ]

                    embedding_model = EmbeddingModel()

                    embeddings = (
                        embedding_model.generate_embeddings(
                            chunk_texts
                        )
                    )

                    vector_store = VectorStore()

                    vector_store.add_documents(
                        chunk_texts,
                        embeddings
                    )

                with st.spinner("Loading language model..."):
                    llm = LLM()

                st.session_state.chunks = chunks
                st.session_state.documents = documents
                st.session_state.vector_store = vector_store
                st.session_state.embedding_model = embedding_model
                st.session_state.llm = llm
                st.session_state.chat_history = []
                st.session_state.ready = True

                st.success(
                    "Documents processed successfully!"
                )

                st.rerun()

            except Exception as error:
                st.error(f"Processing failed: {error}")


# Main application
st.header("💬 Ask Your Documents")

if st.session_state.ready:

    st.write(
        f"Your assistant has access to "
        f"{len(st.session_state.documents)} documents."
    )

    question = st.chat_input(
        "Ask a question about your uploaded documents..."
    )

    # Clear chat
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    # Process new question
    if question:

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            query_embedding = (
                st.session_state.embedding_model
                .generate_embeddings([question])
            )

            results = st.session_state.vector_store.search(
                query_embedding,
                top_k=3,
                threshold=1.0
            )

            if not results:

                response = {
                    "answer": (
                        "I couldn't find relevant information "
                        "in the uploaded documents."
                    ),
                    "sources": []
                }

            else:

                metadata_lookup = {
                    chunk["text"]: chunk
                    for chunk in st.session_state.chunks
                }

                retrieved_chunks = [
                    metadata_lookup[result["text"]]
                    for result in results
                    if result["text"] in metadata_lookup
                ]

                context = "\n\n".join(
                    chunk["text"]
                    for chunk in retrieved_chunks
                )

                answer = st.session_state.llm.generate_answer(
                    question,
                    context
                )

                response = {
                    "answer": answer,
                    "sources": retrieved_chunks
                }

            st.session_state.chat_history.append({
                "question": question,
                "answer": response["answer"],
                "sources": response["sources"]
            })

    # Display chat history
    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):

            st.markdown("### Answer")
            st.write(chat["answer"])

            if chat["sources"]:

                st.markdown("### Sources")

                for chunk in chat["sources"]:

                    st.info(
                        f"📄 {chunk['source']} | "
                        f"Page {chunk['page_number']} | "
                        f"Chunk {chunk['chunk_id']}"
                    )

                    with st.expander("View source text"):
                        st.write(chunk["text"])

else:

    st.info(
        "Upload PDF documents in the sidebar and click "
        "'Process Documents' to get started."
    )

    st.write(
        "Your assistant will search your documents "
        "and generate answers with source citations."
    )
