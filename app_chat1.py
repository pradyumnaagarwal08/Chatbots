import streamlit as st
import pdfplumber
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv
import os
from datetime import date

load_dotenv()
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
gemini_model = genai.GenerativeModel('gemini-3.1-flash-lite')
today_str = date.today().strftime("%B %d, %Y")

st.set_page_config(page_title="DocChat", page_icon="💬", layout="centered")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #2b2d31 0%, #1e1f22 100%);
}
[data-testid="stSidebar"] {
    background: #232428;
}
</style>
""", unsafe_allow_html=True)

st.title("💬 DocChat")
st.caption("A real conversation with your document — remembers context, follow-ups included.")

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

def render_user_bubble(text):
    st.markdown(f"""
    <div style="display:flex; justify-content:flex-end; align-items:flex-end; gap:8px; margin:8px 0;">
        <div style="background-color:#4f6ef7; color:white; padding:10px 16px;
                    border-radius:18px 18px 4px 18px; max-width:70%;">
            {text}
        </div>
        <div style="background-color:#e63946; width:34px; height:34px; border-radius:50%;
                    display:flex; align-items:center; justify-content:center; font-size:18px; flex-shrink:0;">
            🧑
        </div>
    </div>
    """, unsafe_allow_html=True)

def render_assistant_bubble(text):
    st.markdown(f"""
    <div style="display:flex; justify-content:flex-start; align-items:flex-end; gap:8px; margin:8px 0;">
        <div style="background-color:#4a4e69; width:34px; height:34px; border-radius:50%;
                    display:flex; align-items:center; justify-content:center; font-size:18px; flex-shrink:0;">
            💬
        </div>
        <div style="background-color:#3a3b40; color:#e8e8e8; padding:10px 16px;
                    border-radius:18px 18px 18px 4px; max-width:70%;">
            {text}
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- Session state: memory that survives reruns ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "chunk_embeddings" not in st.session_state:
    st.session_state.chunk_embeddings = None

with st.sidebar:
    st.header("⚙️ About")
    st.write("DocChat reads your PDF and lets you have a real, ongoing conversation about it — powered by Gemini.")
    st.write("Built with: pdfplumber, sentence-transformers, Gemini")

uploaded_file = st.file_uploader("📎 Upload your PDF", type="pdf")

if uploaded_file and st.session_state.chunks is None:
    with st.spinner("Reading your document..."):
        pdf_text = extract_text(uploaded_file)
        st.session_state.chunks = chunk_text(pdf_text)
        st.session_state.chunk_embeddings = embed_model.encode(st.session_state.chunks)
    st.success(f"✅ **{uploaded_file.name}** loaded — {len(st.session_state.chunks)} section(s) indexed.")

# --- Display past conversation (manual bubbles, no st.chat_message) ---
for msg in st.session_state.messages:
    if msg["role"] == "user":
        render_user_bubble(msg["content"])
    else:
        render_assistant_bubble(msg["content"])

# --- Chat input (only if a PDF is loaded) ---
if st.session_state.chunks is not None:
    user_query = st.chat_input("Ask something about your PDF...")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        render_user_bubble(user_query)

        with st.spinner("Thinking..."):
            query_embedding = embed_model.encode(user_query)
            similarities = [cosine_similarity(query_embedding, emb) for emb in st.session_state.chunk_embeddings]
            top_chunks = get_top_k_chunks(similarities, st.session_state.chunks, k=4)
            context = "\n\n---\n\n".join(top_chunks)

            history_text = ""
            for m in st.session_state.messages[-6:]:
                history_text += f"{m['role'].capitalize()}: {m['content']}\n"

            prompt = f"""You are answering questions about a document, in an ongoing conversation.
Use only the context below to answer. Each field is separate information — do not merge unrelated details.
When asked for a "summary" or "detailed summary," cover all relevant details from the context broadly — do not focus on any single field like age unless specifically asked about it.
Only calculate age or date-based values if the question specifically asks for them. Today's date is {today_str} — use it only for such calculations, done carefully.
Otherwise, keep answers natural and conversational — not a bullet list or labeled fields.
If the answer isn't in the context, say you don't know.

Conversation so far:
{history_text}

Document context:
{context}

Answer the latest question in a natural, conversational sentence:"""

            response = gemini_model.generate_content(prompt)
            answer = response.text

        render_assistant_bubble(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("👆 Upload a PDF to start chatting.")