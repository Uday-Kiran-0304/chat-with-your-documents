import streamlit as st
import chromadb
from pypdf import PdfReader
import ollama

st.title("📄 Chat With Your Documents (Free - Local AI)")

# In-memory ChromaDB (resets each run)
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="docs")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    reader = PdfReader(uploaded_file)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"

    chunk_size = 500
    chunks = [full_text[i:i+chunk_size] for i in range(0, len(full_text), chunk_size)]

    st.write(f"✅ Loaded document into {len(chunks)} chunks")

    if st.button("Process Document"):
        with st.spinner("Embedding document locally..."):
            for idx, chunk in enumerate(chunks):
                embedding = ollama.embeddings(
                    model="nomic-embed-text",
                    prompt=chunk
                )["embedding"]

                collection.add(
                    ids=[str(idx)],
                    embeddings=[embedding],
                    documents=[chunk]
                )
        st.success("Document processed! Ask a question below.")

    question = st.text_input("Ask a question about the document")

    if question:
        with st.spinner("Thinking locally..."):
            q_embedding = ollama.embeddings(
                model="nomic-embed-text",
                prompt=question
            )["embedding"]

            results = collection.query(
                query_embeddings=[q_embedding],
                n_results=3
            )

            context = "\n\n".join(results["documents"][0])

            response = ollama.chat(
                model="llama3.2",
                messages=[
                    {"role": "system", "content": "Answer the question using only the provided context. If the answer isn't in the context, say so."},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
                ]
            )

            answer = response["message"]["content"]

            st.write("### Answer")
            st.write(answer)

            with st.expander("Show source chunks used"):
                for doc in results["documents"][0]:
                    st.write(doc)
                    st.write("---")