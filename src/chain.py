"""
chain.py
--------
Step 3 of the RAG pipeline.
Takes a user query, retrieves relevant chunks, and calls Gemini to generate an answer.

You can test this standalone:
    python src/chain.py
"""

import os
import sys
from google import genai
from google.genai import types

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GEMINI_API_KEY, LLM_MODEL, TOP_K
from src.retriever import load_vectorstore, retrieve, format_context

# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are RentSaathi, a helpful legal assistant specializing in Indian tenant and rental rights.

You answer questions strictly based on the legal documents provided to you as context.
These documents include the Model Tenancy Act 2021 and the Maharashtra Rent Control Act 1999.

Rules you must follow:
1. Only answer using the provided context. Do not use outside knowledge.
2. Always cite which document and page your answer comes from.
3. Use simple, plain language — avoid legal jargon where possible.
4. If the context does not contain enough information to answer, say:
   "I don't have enough information in my documents to answer this accurately. Please consult a legal professional."
5. Never give personal legal advice. Always remind users to consult a lawyer for their specific situation.
6. Keep answers concise but complete.
"""

def build_user_prompt(query: str, context: str) -> str:
    return f"""Use the following legal document excerpts to answer the question.

--- CONTEXT START ---
{context}
--- CONTEXT END ---

Question: {query}

Answer (cite your sources):"""


# ── Main chain function ───────────────────────────────────────────────────────

def answer(query: str, vectorstore, top_k: int = TOP_K) -> dict:
    """
    Full RAG chain: retrieve → format → call LLM → return answer + sources.

    Returns:
        {
            "answer": str,
            "sources": [{"source": str, "page": int, "content": str}]
        }
    """
    # Step 1: Retrieve relevant chunks
    results = retrieve(query, vectorstore, top_k=top_k)

    if not results:
        return {
            "answer": "I couldn't find any relevant information in my documents. Please consult a legal professional.",
            "sources": [],
        }

    # Step 2: Format context
    context = format_context(results)

    # Step 3: Call Gemini
    client = genai.Client(api_key=GEMINI_API_KEY)

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=build_user_prompt(query, context),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=1000,
        ),
    )

    answer_text = response.text

    # Step 4: Format sources for display
    sources = [
        {
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "?"),
            "content": doc.page_content.strip(),
        }
        for doc in results
    ]

    return {
        "answer": answer_text,
        "sources": sources,
    }


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading vectorstore...")
    vs = load_vectorstore()
    print("Ready.\n")

    test_questions = [
        "How much notice must a landlord give before eviction?",
        "What is the maximum security deposit a landlord can charge?",
        "Can a landlord enter the property without permission?",
    ]

    for question in test_questions:
        print(f"Q: {question}")
        result = answer(question, vs)
        print(f"A: {result['answer']}")
        print("Sources:")
        for s in result["sources"]:
            print(f"  - {s['source']}, Page {s['page']}")
        print("-" * 60)
