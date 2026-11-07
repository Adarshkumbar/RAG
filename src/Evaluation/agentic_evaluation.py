"""
Agentic AI Evaluation - SimpleRAG
==================================
Common scenario: a Travel Support Agent that helps users with trip questions.
Flow: user query -> retrieve relevant policy docs -> LLM agent answers -> evaluate.

Evaluators (LLM-as-a-judge, all return score 0..1):
  1. Correctness      : model response vs reference answer
  2. Relevance        : model response vs user input
  3. Groundedness     : model response vs retrieved docs (no hallucination)
  4. Retrieval relevance: retrieved docs vs user input

Run:  python src/Evaluation/agentic_evaluation.py
Requires: GROQ_API_KEY in .env at the SimpleRAG project root.
"""

import os
import sys
import re
import json
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 0. Setup & imports
# ---------------------------------------------------------------------------
# Resolve project root (two levels up from this file: src/Evaluation -> SimpleRAG)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # SimpleRAG project root
for p in (ROOT, os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

load_dotenv(os.path.join(ROOT, ".env"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

print(f"[Info] Project root: {ROOT}")
print(f"[Info] GROQ_API_KEY set: {bool(GROQ_API_KEY)}")
print(f"[Info] GROQ_MODEL: {GROQ_MODEL}")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing. Add it to .env at the project root.")

from langchain_groq import ChatGroq

llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name=GROQ_MODEL, temperature=0.1, max_tokens=1024)


def judge(prompt: str, low: float = 1.0, high: float = 5.0) -> float:
    """Ask the judge LLM for a numeric score and normalize it to 0..1."""
    try:
        resp = llm.invoke(prompt)
        content = resp.content if hasattr(resp, "content") else str(resp)
    except Exception as e:
        print(f"[Warn] judge call failed: {e}")
        return 0.0
    match = re.search(r"Score:\s*(\d+(?:\.\d+)?)", content)
    val = float(match.group(1)) if match else low
    return (val - low) / (high - low)


# ---------------------------------------------------------------------------
# 1. Common agentic scenario: Travel Support Agent
# ---------------------------------------------------------------------------
# Small in-memory knowledge base (so this file is runnable without FAISS built).
KNOWLEDGE_BASE = [
    {
        "id": "doc1",
        "text": "Flight changes are allowed up to 24 hours before departure with no fee.",
        "source": "travel_policy.pdf",
    },
    {
        "id": "doc2",
        "text": "Baggage allowance: one carry-on (max 7 kg) and one checked bag (max 23 kg) included.",
        "source": "travel_policy.pdf",
    },
    {
        "id": "doc3",
        "text": "Visa requirements: EU citizens do not need a visa for stays under 90 days in the Schengen area.",
        "source": "visa_guide.pdf",
    },
    {
        "id": "doc4",
        "text": "Hotel check-in is from 15:00; early check-in can be requested subject to availability.",
        "source": "hotel_policy.pdf",
    },
    {
        "id": "doc5",
        "text": "Travel insurance covers trip cancellation due to illness or severe weather.",
        "source": "insurance_faq.pdf",
    },
]


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Simple keyword-overlap retrieval (stand-in for vector search)."""
    q_words = set(query.lower().split())
    scored = []
    for doc in KNOWLEDGE_BASE:
        d_words = set(doc["text"].lower().split())
        overlap = len(q_words & d_words)
        if overlap > 0:
            scored.append((overlap, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


def travel_agent(query: str) -> dict:
    """
    Agentic flow: retrieve relevant docs, then generate an answer grounded in them.
    Returns the response plus the retrieved context (needed for groundedness / retrieval relevance).
    """
    retrieved = retrieve(query, top_k=3)
    context = "\n".join(f"- [{d['id']}] {d['text']} (source: {d['source']})" for d in retrieved)
    if not context:
        context = "No relevant documents found."

    prompt = (
        "You are a helpful travel support agent. Answer the user's question using ONLY "
        "the provided context. If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\nAnswer:"
    )
    response = llm.invoke(prompt)
    answer = response.content if hasattr(response, "content") else str(response)

    return {
        "response": answer,
        "retrieved_docs": retrieved,
        "context": context,
    }


# ---------------------------------------------------------------------------
# 2. Evaluator 1: Correctness (response vs reference answer)
# ---------------------------------------------------------------------------
# Explanation:
#   Measures whether the agent's final answer matches the trusted reference answer.
#   Needed to verify the agent actually answers correctly (factual accuracy).
#   LLM-as-a-judge compares response against the reference and returns 0..1.

correctness_instr = (
    "You are an evaluator. Score the model response 1-5 for correctness against the reference answer. "
    "5 = fully correct, 1 = wrong. Reply only: Score: <number>"
)


def correctness_evaluator(response: str, reference: str) -> dict:
    prompt = (
        correctness_instr
        + f"\n\nQuestion: {reference.get('question','')}"
        + f"\nReference Answer: {reference.get('answer','')}"
        + f"\nModel Response: {response}"
        + "\nScore:"
    )
    return {"key": "correctness", "score": judge(prompt, 1, 5)}


# ---------------------------------------------------------------------------
# 3. Evaluator 2: Relevance (response vs input)
# ---------------------------------------------------------------------------
# Explanation:
#   Measures whether the response actually addresses the user's input/question.
#   A fluent answer that is off-topic scores low. Needed to catch dodging or padding.

relevance_instr = (
    "You are an evaluator. Score the model response 1-5 for relevance to the user's input/question. "
    "5 = directly addresses the question, 1 = off-topic. Reply only: Score: <number>"
)


def relevance_evaluator(response: str, user_input: str) -> dict:
    prompt = (
        relevance_instr
        + f"\n\nUser Input: {user_input}"
        + f"\nModel Response: {response}"
        + "\nScore:"
    )
    return {"key": "relevance", "score": judge(prompt, 1, 5)}


# ---------------------------------------------------------------------------
# 4. Evaluator 3: Groundedness (response vs retrieved docs)
# ---------------------------------------------------------------------------
# Explanation:
#   Measures whether every claim in the response is supported by the retrieved documents.
#   Catches hallucination: the agent must not state facts outside the retrieved context.

groundedness_instr = (
    "You are an evaluator. Score the model response 1-5 for groundedness against the retrieved documents. "
    "5 = every claim is supported by the docs, 1 = makes up facts not in the docs. Reply only: Score: <number>"
)


def groundedness_evaluator(response: str, retrieved_docs: list[dict]) -> dict:
    docs_text = "\n".join(f"- {d['text']} (source: {d['source']})" for d in retrieved_docs) or "None"
    prompt = (
        groundedness_instr
        + f"\n\nRetrieved Documents:\n{docs_text}"
        + f"\nModel Response: {response}"
        + "\nScore:"
    )
    return {"key": "groundedness", "score": judge(prompt, 1, 5)}


# ---------------------------------------------------------------------------
# 5. Evaluator 4: Retrieval relevance (retrieved docs vs input)
# ---------------------------------------------------------------------------
# Explanation:
#   Measures whether the retrieved documents are relevant to the user's input.
#   Evaluates the retrieval step independently of generation. Needed to debug
#   whether failures come from bad retrieval or bad generation.

retrieval_relevance_instr = (
    "You are an evaluator. Score the retrieved documents 1-5 for relevance to the user's input/question. "
    "5 = all retrieved docs are relevant, 1 = none are relevant. Reply only: Score: <number>"
)


def retrieval_relevance_evaluator(retrieved_docs: list[dict], user_input: str) -> dict:
    docs_text = "\n".join(f"- {d['text']} (source: {d['source']})" for d in retrieved_docs) or "None"
    prompt = (
        retrieval_relevance_instr
        + f"\n\nUser Input: {user_input}"
        + f"\nRetrieved Documents:\n{docs_text}"
        + "\nScore:"
    )
    return {"key": "retrieval_relevance", "score": judge(prompt, 1, 5)}


# ---------------------------------------------------------------------------
# 6. Test dataset & run evaluation
# ---------------------------------------------------------------------------
TEST_CASES = [
    {
        "user_input": "Can I change my flight and is there a fee?",
        "reference_answer": "Yes, flight changes are allowed up to 24 hours before departure with no fee.",
    },
    {
        "user_input": "How much baggage can I bring?",
        "reference_answer": "One carry-on (max 7 kg) and one checked bag (max 23 kg) are included.",
    },
    {
        "user_input": "Do EU citizens need a visa for a short trip?",
        "reference_answer": "EU citizens do not need a visa for stays under 90 days in the Schengen area.",
    },
    {
        "user_input": "What time is hotel check-in?",
        "reference_answer": "Hotel check-in is from 15:00.",
    },
    {
        "user_input": "Does travel insurance cover trip cancellation?",
        "reference_answer": "Travel insurance covers trip cancellation due to illness or severe weather.",
    },
]


def run_evaluation() -> list[dict]:
    results = []
    for i, tc in enumerate(TEST_CASES, 1):
        user_input = tc["user_input"]
        reference = tc["reference_answer"]

        # Agentic flow
        result = travel_agent(user_input)
        response = result["response"]
        retrieved_docs = result["retrieved_docs"]

        # Run all four evaluators
        c = correctness_evaluator(response, {"question": user_input, "answer": reference})
        r = relevance_evaluator(response, user_input)
        g = groundedness_evaluator(response, retrieved_docs)
        rr = retrieval_relevance_evaluator(retrieved_docs, user_input)

        results.append(
            {
                "case": i,
                "user_input": user_input,
                "reference": reference,
                "response": response,
                "retrieved_docs": retrieved_docs,
                "correctness": c["score"],
                "relevance": r["score"],
                "groundedness": g["score"],
                "retrieval_relevance": rr["score"],
            }
        )

        safe_input = user_input.encode("ascii", errors="replace").decode("ascii")
        safe_response = response.encode("ascii", errors="replace").decode("ascii")
        print(f"\n--- Case {i}: {safe_input} ---")
        print(f"Response: {safe_response[:180]}")
        print(
            f"Correctness: {c['score']:.2f} | Relevance: {r['score']:.2f} | "
            f"Groundedness: {g['score']:.2f} | RetrievalRel: {rr['score']:.2f}"
        )

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    n = len(results)
    for metric in ["correctness", "relevance", "groundedness", "retrieval_relevance"]:
        avg = sum(res[metric] for res in results) / n if n else 0.0
        print(f"Average {metric}: {avg:.2f} / 1.0")
    print(f"Cases evaluated: {n}")
    return results


if __name__ == "__main__":
    run_evaluation()
