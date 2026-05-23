"""
retriever.py
------------
Step 2 of the RAG pipeline.
Loads the saved FAISS index and retrieves the most relevant chunks for a query.

You can test this standalone:
    python src/retriever.py
"""

import os
import sys

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FAISS_INDEX_PATH, EMBEDDING_MODEL, TOP_K


def load_vectorstore() -> FAISS:
    """Load the saved FAISS index from disk."""
    if not os.path.exists(FAISS_INDEX_PATH):
        raise FileNotFoundError(
            f"FAISS index not found at '{FAISS_INDEX_PATH}'.\n"
            "Please run `python src/ingest.py` first."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )

    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True,  # safe here since we created the index ourselves
    )
    return vectorstore


def retrieve(query: str, vectorstore: FAISS, top_k: int = TOP_K) -> list:
    """
    Given a query, return the top-k most relevant chunks.

    Returns a list of LangChain Document objects, each with:
        - .page_content  → the actual text chunk
        - .metadata      → {"source": "filename.pdf", "page": 3}
    """
    results = vectorstore.similarity_search(query, k=top_k)
    return results


def format_context(results: list) -> str:
    """Format retrieved chunks into a single context string for the LLM."""
    context_parts = []
    for i, doc in enumerate(results):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        context_parts.append(
            f"[Source {i+1}: {source}, Page {page}]\n{doc.page_content.strip()}"
        )
    return "\n\n".join(context_parts)


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading FAISS index...")
    vs = load_vectorstore()
    print("Index loaded.\n")

    test_queries = [
        "How much notice must a landlord give before eviction?",
        "What is the maximum security deposit a landlord can charge?",
        "Can a landlord enter the property without permission?",
    ]

    for query in test_queries:
        print(f"Query: {query}")
        results = retrieve(query, vs)
        print(f"Top {len(results)} chunks retrieved:")
        for i, doc in enumerate(results):
            print(f"  [{i+1}] Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')}")
            print(f"       {doc.page_content[:150].strip()}...")
        print()
