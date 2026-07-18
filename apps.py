import streamlit as st
import pdfplumber
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="centered")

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

st.title("📄 Chat with your PDF")
st.caption("Upload any PDF and ask questions — answered using only your document's content.")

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

with st.sidebar:
    st.header("⚙️ About")
    st.write("This chatbot reads your PDF and answers questions using a local, private AI model — nothing leaves your computer.")
    st.write("Built with: pdfplumber, sentence-transformers, Ollama")

uploaded_file = st.file_uploader("📎 Upload your PDF", type="pdf")

if uploaded_file:
    with st.spinner("Reading your document..."):
        pdf_text = extract_text(uploaded_file)
        chunks = chunk_text(pdf_text)
        chunk_embeddings = model.encode(chunks)

    st.success(f"✅ **{uploaded_file.name}** loaded — {len(chunks)} section(s) indexed and ready.")

    user_query = st.text_input("💬 Ask a question about the PDF:")

    if user_query:
        with st.spinner("🤔 Thinking..."):
            query_embedding = model.encode(user_query)
            similarities = [cosine_similarity(query_embedding, emb) for emb in chunk_embeddings]
            best_chunk_index = np.argmax(similarities)
            retrieved_chunk = chunks[best_chunk_index]

            prompt = f"""Answer the question using only the context below. Each field (like birthplace, date of birth, address) is separate information — do not combine or merge different fields together. If the answer isn't in the context, say you don't know.
Context:
{retrieved_chunk}

Question: {user_query}

Answer:"""

            response = ollama.chat(model='phi3', messages=[
                {'role': 'user', 'content': prompt}
            ],options={'temperature': 0.1})
            answer = response['message']['content']

        st.markdown("### 🧠 Answer")
        st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

        with st.expander("🔍 See the source text used for this answer"):
            st.write(retrieved_chunk)
else:
    st.info("👆 Upload a PDF to get started.")