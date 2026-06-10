import tempfile

import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain_community.document_loaders import (
    PyPDFLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_huggingface import (
    HuggingFaceEmbeddings
)

from langchain_chroma import Chroma

load_dotenv()

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI PDF Assistant",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown(
    """
<style>

.main {
    padding-top: 1rem;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #888888;
    margin-bottom: 30px;
}

.card {
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #dddddd;
    margin-top: 10px;
}

.sidebar-title {
    font-size: 22px;
    font-weight: bold;
}

</style>
""",
    unsafe_allow_html=True
)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    """
<div class="title">
AI PDF Assistant
</div>

<div class="subtitle">
Retrieval-Augmented Generation using LangChain, Chroma and Groq
</div>
""",
    unsafe_allow_html=True
)

# ==========================================
# SESSION STATE
# ==========================================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "retrieved_docs" not in st.session_state:
    st.session_state.retrieved_docs = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-title">Dashboard</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.write("### Features")

    st.write("- PDF Upload")
    st.write("- Semantic Search")
    st.write("- Chroma Vector Store")
    st.write("- Groq LLM")
    st.write("- RAG Pipeline")

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type="pdf"
    )

# ==========================================
# PDF PROCESSING
# ==========================================

if uploaded_file and not st.session_state.pdf_processed:

    with st.spinner(
        "Processing PDF and creating embeddings..."
    ):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp_file:

            tmp_file.write(
                uploaded_file.read()
            )

            pdf_path = tmp_file.name

        # Load PDF

        loader = PyPDFLoader(pdf_path)

        docs = loader.load()

        # Split

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(
            docs
        )

        # Embeddings

        embeddings = HuggingFaceEmbeddings(
            model_name=
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Chroma

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        st.session_state.vectorstore = (
            vectorstore
        )

        st.session_state.docs = docs

        st.session_state.chunks = chunks

        st.session_state.pdf_processed = True

# ==========================================
# PDF INFO
# ==========================================

if st.session_state.pdf_processed:

    st.success("PDF processed successfully")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Pages",
        len(st.session_state.docs)
    )

    col2.metric(
        "Chunks",
        len(st.session_state.chunks)
    )

    col3.metric(
        "Retriever K",
        3
    )

    st.markdown(
        f"""
        <div class="card">
        <b>File:</b> {uploaded_file.name}<br>
        <b>Size:</b> {round(uploaded_file.size / 1024,2)} KB
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================
# CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

# ==========================================
# CHAT INPUT
# ==========================================

question = st.chat_input(
    "Ask a question about the PDF..."
)

if (
    question
    and st.session_state.vectorstore
):

    # User Message

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)

    # Retriever

    retriever = (
        st.session_state.vectorstore
        .as_retriever(
            search_kwargs={"k": 3}
        )
    )

    retrieved_docs = retriever.invoke(
        question
    )

    st.session_state.retrieved_docs = (
        retrieved_docs
    )

    context = "\n\n".join(
        doc.page_content
        for doc in retrieved_docs
    )

    # LLM

    llm = ChatGroq(
        model="llama-3.3-70b-versatile"
    )

    prompt = f"""
You are a helpful PDF assistant.

Answer ONLY from the provided context.

If the answer is not found in the context,
respond with:

"I could not find that information in the PDF."

Context:
{context}

Question:
{question}
"""

    with st.spinner(
        "Generating response..."
    ):

        response = llm.invoke(
            prompt
        )

        answer = response.content

    with st.chat_message(
        "assistant"
    ):

        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

# ==========================================
# RETRIEVED CONTEXT
# ==========================================

if st.session_state.retrieved_docs:

    with st.expander(
        "Retrieved Context"
    ):

        for i, doc in enumerate(
            st.session_state.retrieved_docs
        ):

            st.write(
                f"Chunk {i + 1}"
            )

            st.write(
                doc.page_content[:1000]
            )

            st.divider()