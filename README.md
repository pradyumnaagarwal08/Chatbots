# 📄 Briefly — Smarter document search, powered by AI

Briefly is a RAG (Retrieval-Augmented Generation) chatbot that lets you upload any PDF and ask questions about it — answered using only the document's actual content, not guesses.

🔗 **Live demo:** [Add your Streamlit app link here]

## How it works

1. **Extract** — pulls text from the uploaded PDF (`pdfplumber`)
2. **Chunk** — splits the text into overlapping sections for better context handling
3. **Embed** — converts each chunk into a vector using `sentence-transformers`, capturing meaning, not just keywords
4. **Retrieve** — finds the top-k most relevant chunks for a given question using cosine similarity
5. **Generate** — sends the question + retrieved chunks to an LLM (Google Gemini) to produce a grounded, accurate answer

## Tech stack

- **Frontend/UI:** Streamlit
- **PDF extraction:** pdfplumber
- **Embeddings:** sentence-transformers (`all-MiniLM-L6-v2`)
- **LLM:** Google Gemini API
- **Retrieval:** Manual cosine similarity, top-k chunk retrieval

## Two versions in this repo

- `app_gemini.py` — cloud-powered version (Gemini API), fast and deployable — **this is the live version**
- `app.py` — fully local/offline version using Ollama (LLaMA2), free but slower — built first to understand the pipeline from first principles before using any framework or paid API

## Key engineering decisions

- **Top-k retrieval (not just top-1)** — improves accuracy on longer, multi-chunk documents
- **Prompt engineering for grounding** — explicitly instructs the model to only use provided context and admit when it doesn't know something, reducing hallucination
- **Temperature tuning** — lowered for more consistent, factual answers over creative variance
- **Local-first development** — built and validated the full pipeline for free using local models before introducing any paid API, understanding every step rather than relying on a framework

## What I'd improve next

- True whole-document summarization via map-reduce summarization (currently top-k retrieval works well for Q&A but not exhaustive full-document summaries)
- Dedicated table extraction for documents with heavy tabular data
- Support for scanned/image-based PDFs via OCR

---
Built as a personal project to learn RAG and LLM application development end-to-end.