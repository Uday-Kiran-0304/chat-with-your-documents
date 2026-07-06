# Chat With Your Documents 📄

A free, local RAG (Retrieval-Augmented Generation) app that lets you upload a PDF and ask questions about it — powered entirely by open-source AI running on your own machine (Ollama), no API keys or costs required.

## How it works
1. Upload a PDF
2. The app splits it into chunks and creates embeddings using `nomic-embed-text`
3. Your question is matched against the most relevant chunks
4. `llama3.2` generates an answer using only that context

## Tech Stack
- Python
- Streamlit (UI)
- ChromaDB (vector storage)
- Ollama (local LLM + embeddings)
- pypdf (PDF parsing)

## Setup
1. Install [Ollama](https://ollama.com)
2. Pull the models:
