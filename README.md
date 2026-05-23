# RentSaathi — Indian Tenant Rights Chatbot

RentSaathi is a RAG (Retrieval-Augmented Generation) chatbot that answers questions about tenant and rental rights in India. It retrieves answers strictly from legal documents — the Model Tenancy Act 2021 and the Maharashtra Rent Control Act 1999 — and cites the exact source and page for every answer.

## What it does

- Answers tenant rights questions in plain English
- Grounds every answer in actual legal documents — no hallucinations
- Cites the source document and page number for transparency
- Says "I don't know" when the answer isn't in the documents

## Tech Stack

- Retrieval: FAISS + sentence-transformers (all-MiniLM-L6-v2)
- LLM: Google Gemini API
- Orchestration: LangChain
- UI: Streamlit

## Setup

```bash
pip install -r requirements.txt
python src/ingest.py
streamlit run app.py
```

Requires a Gemini API key in a `.env` file as `GEMINI_API_KEY`.

## Disclaimer

This tool provides general legal information only, not legal advice. Always consult a qualified lawyer for your specific situation.
