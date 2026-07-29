# 📄 Briefly & DocChat — PDF Q&A chatbots powered by AI

Two RAG (Retrieval-Augmented Generation) chatbots that let you upload a PDF and get answers grounded in the document's actual content.

- **Briefly** — quick, single-turn Q&A
- **DocChat** — conversational version with memory, so follow-ups work naturally

🔗 **Briefly:** https://askbriefly.streamlit.app/
🔗 **DocChat:** https://docchat-ai1.streamlit.app/

## How it works

Upload PDF → extract text (`pdfplumber`) → chunk it → embed with `sentence-transformers` → retrieve top-k relevant chunks (cosine similarity) → generate a grounded answer with Google Gemini.

## Tech stack

Streamlit · pdfplumber · sentence-transformers (`all-MiniLM-L6-v2`) · Google Gemini API

## Files

| File | Description |
|---|---|
| `app.py` | Local/offline version (Ollama) — built first to learn the pipeline from scratch, no API cost |
| `app_gemini.py` | Cloud version (Gemini) — **deployed as Briefly** |
| `app_chat1.py` | Refined conversational version with custom HTML chat bubbles — **deployed as DocChat** |

## Key decisions

- **Top-k retrieval** instead of single-chunk, for better accuracy on longer documents
- **Grounded prompting** — model only answers from provided context, says "I don't know" otherwise
- **Session-based memory** (DocChat) for multi-turn conversation
- **Date-aware prompting** — fixes LLMs' unreliable date/age math by passing today's date explicitly
- **Built local-first** (free, Ollama) before adding a paid-tier cloud API, to understand the full pipeline

## Next improvements

- Map-reduce summarization for full-document summaries
- Better table extraction
- OCR for scanned PDFs

---
Personal project to learn RAG and LLM application development end-to-end.