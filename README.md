# Chat With PDF using Streamlit, LangChain, and Groq

## Overview

This project is an AI-powered Chat With PDF application built using LangChain and Groq.

Users can upload a PDF document and ask questions related to its content. The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from the uploaded document and generate accurate answers.

---

## Features

* Upload PDF documents
* Automatic document processing
* Document chunking
* Semantic search using embeddings
* Chroma Vector Database
* Groq LLM integration
* Chat interface using Streamlit
* Session-based conversation history

---

## Tech Stack

* Python
* Streamlit
* LangChain
* Groq
* HuggingFace Embeddings
* Chroma Vector Database
* PyPDF

---

## Architecture

User Uploads PDF
↓
PyPDFLoader
↓
Text Splitter
↓
Embeddings
↓
Chroma Vector Store
↓
Retriever
↓
Groq LLM
↓
Answer

---

## Installation

```bash
pip install streamlit
pip install langchain
pip install langchain-groq
pip install langchain-community
pip install langchain-text-splitters
pip install langchain-huggingface
pip install langchain-chroma
pip install sentence-transformers
pip install pypdf
pip install python-dotenv
```

## Environment Variables

Create a .env file:

```env
GROQ_API_KEY=your_groq_api_key
```

## Run Application

```bash
streamlit run app.py
```

## How It Works

1. Upload a PDF file.
2. The document is loaded using PyPDFLoader.
3. The text is split into chunks.
4. Embeddings are generated using HuggingFace.
5. Chunks are stored in Chroma.
6. User asks questions.
7. Relevant chunks are retrieved.
8. Groq generates answers using the retrieved context.

---

## Example Questions

```text
What is LangChain?

Summarize chapter 1.

What are the key concepts discussed?

Explain the architecture mentioned in the document.
```

## Project Structure

```text
chat-with-pdf/
│
├── app.py
├── .env
├── requirements.txt
├── README.md
│
├── data/
│   └── sample.pdf
│
└── chroma_db/
```

## Learning Outcomes

This project demonstrates:

* Retrieval-Augmented Generation (RAG)
* PDF Processing
* Semantic Search
* Vector Databases
* LangChain Pipelines
* LLM Integration
* Streamlit UI Development

## Future Enhancements

* Multi-PDF Support
* Conversational RAG
* Persistent Chroma Storage
* Source References
* Response Streaming
* LangSmith Monitoring
* Agentic RAG
* LangGraph Workflows

## Resume Description

Built an AI-powered Chat With PDF application using LangChain, Groq, HuggingFace Embeddings, and Chroma Vector Database. Implemented document ingestion, chunking, semantic retrieval, and retrieval-augmented generation with an interactive Streamlit interface for document-based question answering.
