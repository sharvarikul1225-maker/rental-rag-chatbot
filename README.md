# ⚖️ RentSaathi — Indian Tenant Rights Chatbot

A RAG (Retrieval-Augmented Generation) chatbot that answers questions about tenant and rental rights in India, grounded in actual legal documents.

**Powered by:** Model Tenancy Act 2021 + Maharashtra Rent Control Act 1999 + Claude API

---

## 🚀 Quick Start

### 1. Clone and install
```bash
git clone https://github.com/yourusername/rental-rag-chatbot
cd rental-rag-chatbot
pip install -r requirements.txt
```

### 2. Add your API key
```bash
cp .env.example .env
# Edit .env and add your Anthropic API key
```

### 3. Add legal PDFs
Download and place these PDFs in `data/raw/`:
- [Model Tenancy Act 2021](https://mohua.gov.in/upload/uploadfiles/files/ModelTenancyAct2021.pdf)
- [Maharashtra Rent Control Act 1999](https://maharashtra.gov.in)

### 4. Run ingestion (once)
```bash
python src/ingest.py
```

### 5. Launch the app
```bash
streamlit run app.py
```

---

## 🏗️ Architecture

```
User Question
     ↓
Embed query (sentence-transformers)
     ↓
Search FAISS index → Top 5 relevant chunks
     ↓
Build prompt: chunks + question
     ↓
Claude API → Grounded answer with citations
     ↓
Display answer + source documents
```

---

## 📁 Project Structure

```
rental-rag-chatbot/
├── data/
│   ├── raw/              ← PDFs go here
│   └── processed/        ← chunked text (auto-generated)
├── embeddings/
│   └── faiss_index/      ← FAISS index (auto-generated)
├── src/
│   ├── ingest.py         ← PDF → chunks → FAISS
│   ├── retriever.py      ← query → top-k chunks
│   └── chain.py          ← chunks + query → Claude answer
├── eval/
│   ├── test_questions.txt
│   └── eval_results.csv
├── app.py                ← Streamlit UI
├── config.py             ← all settings
├── requirements.txt
└── .env.example
```

---

## ⚙️ Configuration

Edit `config.py` to tune the pipeline:

| Setting | Default | What it does |
|---|---|---|
| `CHUNK_SIZE` | 500 | tokens per chunk |
| `CHUNK_OVERLAP` | 50 | overlap between chunks |
| `TOP_K` | 5 | chunks retrieved per query |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | local embedding model |

---

## 📊 Evaluation

Run your 8 test questions and log results in `eval/eval_results.csv`:

| Question | Chunk Size | Top-K | Answer Quality (1-5) | Correct Source? |
|---|---|---|---|---|
| How much notice for eviction? | 500 | 5 | 4 | ✅ |

---

## ⚠️ Disclaimer

RentSaathi provides general legal information only, not legal advice. Always consult a qualified lawyer for your specific situation.
