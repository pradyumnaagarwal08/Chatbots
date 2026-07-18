import streamlit as st
import pdfplumber
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
gemini_model = genai.GenerativeModel('gemini-3.1-flash-lite')

st.set_page_config(page_title="Briefly", page_icon="📄", layout="centered")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0d1b2a 0%, #1b263b 50%, #274156 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #1b263b 100%);
}
.answer-box {
    background-color: #8e3b46;
    padding: 20px;
    border-radius: 10px;
    color: white;
    font-size: 16px;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)

st.title("📄 Briefly")
st.caption("Smarter document search, powered by AI.")

embed_model = SentenceTransformer('all-MiniLM-L6-v2')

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

def get_top_k_chunks(similarities, chunks, k=4):
    top_indices = np.argsort(similarities)[-k:][::-1]
    return [chunks[i] for i in top_indices]

with st.sidebar:
    st.header("⚙️ About")
    st.write("Briefly reads your PDF and answers questions using Google Gemini — fast, accurate, and grounded in your document.")
    st.write("Built with: pdfplumber, sentence-transformers, Gemini")

uploaded_file = st.file_uploader("📎 Upload your PDF", type="pdf")

if uploaded_file:
    with st.spinner("Reading your document..."):
        pdf_text = extract_text(uploaded_file)
        chunks = chunk_text(pdf_text)
        chunk_embeddings = embed_model.encode(chunks)

    st.success(f"✅ **{uploaded_file.name}** loaded — {len(chunks)} section(s) indexed and ready.")

    user_query = st.text_input("💬 Ask a question about the PDF:")

    if user_query:
        with st.spinner("🤔 Thinking..."):
            query_embedding = embed_model.encode(user_query)
            similarities = [cosine_similarity(query_embedding, emb) for emb in chunk_embeddings]
            top_chunks = get_top_k_chunks(similarities, chunks, k=4)
            context = "\n\n---\n\n".join(top_chunks)
            

            prompt = f"""Answer the question based only on the context below, in a clear, natural, conversational sentence — not a bullet list or labeled fields. Each field (like birthplace, date of birth, address) is separate information — do not combine or merge different fields together. If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {user_query}

Answer:"""

            response = gemini_model.generate_content(prompt)
            answer = response.text

        st.markdown("### 🧠 Answer")
        st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

        with st.expander("🔍 See the source text used for this answer"):
            st.write(context)
else:
    st.info("👆 Upload a PDF to get started.")