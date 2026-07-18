import streamlit as st
import pdfplumber
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

st.title("📄 Chat with your PDF")
st.write("Upload a PDF and ask questions about it.")

# Load the embedding model once
model = SentenceTransformer('all-MiniLM-L6-v2')

def extract_text(uploaded_file):
    full_text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"
    return full_text

def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

uploaded_file = st.file_uploader("Upload your PDF Here !!", type="pdf")
user_query = st.text_input("Ask a question about the PDF:")

if uploaded_file and user_query:
    with st.spinner("Reading PDF and generating answer..."):
        pdf_text = extract_text(uploaded_file)
        chunks = chunk_text(pdf_text)

        chunk_embeddings = model.encode(chunks)
        query_embedding = model.encode(user_query)

        similarities = [cosine_similarity(query_embedding, emb) for emb in chunk_embeddings]
        best_chunk_index = np.argmax(similarities)
        retrieved_chunk = chunks[best_chunk_index]

        prompt = f"""Answer the question based only on the context below. If the answer isn't in the context, say you don't know.

Context:
{retrieved_chunk}

Question: {user_query}

Answer:"""

        response = ollama.chat(model='phi3', messages=[
            {'role': 'user', 'content': prompt}
        ])

        answer = response['message']['content']

    st.markdown("### 🧠 Answer")
    st.success(answer)