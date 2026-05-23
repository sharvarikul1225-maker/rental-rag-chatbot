"""
ingest.py
---------
Step 1 of the RAG pipeline.
Loads PDFs from data/raw/, chunks them, embeds them, and saves the FAISS index.

Run this once (or whenever you add new documents):
    python src/ingest.py
"""

import os
import pickle
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR,
    PROCESSED_DIR,
    FAISS_INDEX_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
)


def load_pdfs(data_dir: str) -> list:
    """Load all PDFs from the given directory."""
    documents = []
    pdf_files = list(Path(data_dir).glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{data_dir}'. Please add your legal PDFs there.")

    for pdf_path in pdf_files:
        print(f"  Loading: {pdf_path.name}")
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()

        # Tag each chunk with its source filename for citation later
        for doc in docs:
            doc.metadata["source"] = pdf_path.name

        documents.extend(docs)
        print(f"    → {len(docs)} pages loaded")

    print(f"\nTotal pages loaded: {len(documents)}")
    return documents


def chunk_documents(documents: list) -> list:
    """Split documents into smaller chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],  # tries to split on paragraphs first
    )
    chunks = splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")
    return chunks


def save_processed_text(chunks: list, output_dir: str):
    """Optional: save chunks as .txt for debugging and inspection."""
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "all_chunks.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            f.write(f"--- Chunk {i+1} | Source: {chunk.metadata.get('source', 'unknown')} | Page: {chunk.metadata.get('page', '?')} ---\n")
            f.write(chunk.page_content.strip())
            f.write("\n\n")
    print(f"Chunks saved to: {output_path}")


def embed_and_save(chunks: list, index_path: str):
    """Embed chunks using HuggingFace model and save FAISS index."""
    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    print("  (This downloads ~90MB on first run — subsequent runs are instant)")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},  # change to "cuda" if you have a GPU
    )

    print("Embedding chunks and building FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs(index_path, exist_ok=True)
    vectorstore.save_local(index_path)
    print(f"FAISS index saved to: {index_path}")

    return vectorstore


def main():
    print("=" * 50)
    print("RAG Ingest Pipeline — Tenant Rights Chatbot")
    print("=" * 50)

    # Step 1: Load PDFs
    print("\n[Step 1] Loading PDFs...")
    documents = load_pdfs(DATA_DIR)

    # Step 2: Chunk
    print("\n[Step 2] Chunking documents...")
    chunks = chunk_documents(documents)

    # Step 3: Save processed text (optional, for debugging)
    print("\n[Step 3] Saving processed chunks for inspection...")
    save_processed_text(chunks, PROCESSED_DIR)

    # Step 4: Embed and save FAISS index
    print("\n[Step 4] Embedding and saving FAISS index...")
    embed_and_save(chunks, FAISS_INDEX_PATH)

    print("\n✅ Ingestion complete! You can now run the chatbot.")


if __name__ == "__main__":
    main()
