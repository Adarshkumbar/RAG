import os
import re
import sys
from dotenv import load_dotenv

# Ensure project root is on the path so `src.simplerag` is importable
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")

print("[Info] Environment variables loaded.")
print(f"[Info] Project root: {ROOT}")
print(f"[Info] GROQ_API_KEY set: {bool(GROQ_API_KEY)}")
print(f"[Info] GROQ_MODEL: {GROQ_MODEL}")
print(f"[Info] LANGSMITH_API_KEY set: {bool(LANGSMITH_API_KEY)}")

if not GROQ_API_KEY:
    print("[Warn] GROQ_API_KEY is missing - LLM calls will fail. Add it to .env")

# ---------------------------------------------------------------------------
# 1. Evaluation examples (passed directly to evaluators)
# ---------------------------------------------------------------------------
examples = [
    {
        "inputs": {"question": "What is the capital of France?"},
        "outputs": {"answer": "The capital of France is Paris."},
    },
    {
        "inputs": {"question": "What is the largest planet in our solar system?"},
        "outputs": {"answer": "The largest planet in our solar system is Jupiter."},
    },
    {
        "inputs": {"question": "Who wrote 'To Kill a Mockingbird'?"},
        "outputs": {"answer": "'To Kill a Mockingbird' was written by Harper Lee."},
    },
    {
        "inputs": {"question": "What is the boiling point of water?"},
        "outputs": {"answer": "The boiling point of water is 100 degrees Celsius at standard atmospheric pressure."},
    },
    {
        "inputs": {"question": "What is the speed of light?"},
        "outputs": {"answer": "The speed of light in a vacuum is approximately 299,792 kilometers per second."},
    },
]

print(f"[Info] {len(examples)} evaluation examples ready.")

# ---------------------------------------------------------------------------
# 2. RAG chain target (returns answer + retrieved context for RAG triad metrics)
# ---------------------------------------------------------------------------
from langchain_groq import ChatGroq
from src.simplerag.search import RAGSearch

llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name=GROQ_MODEL, temperature=0.1, max_tokens=1024)

rag = RAGSearch(
    persist_dir="data/faiss_index",
    embedding_model_name="all-MiniLM-L6-v2",
    index_path=None,
)

def rag_chain(inputs: dict) -> dict:
    """Retrieve context, then generate the answer. Returns both (needed for RAG triad metrics)."""
    question = inputs.get("question", "")

    results = rag.vector_store.query(question, top_k=3)
    texts = []
    sources = []
    for r in results or []:
        md = r.get("metadata") if isinstance(r, dict) else None
        if md and md.get("text"):
            texts.append(md["text"])
            sources.append(md.get("source", ""))
    context = "\n\n".join(texts)

    if not context:
        return {"answer": "No relevant documents found.", "context": "", "sources": []}

    prompt = "Given the following context:\n" + context + "\n\nAnswer the following question: " + question
    response = llm.invoke([prompt])
    answer = response.content if hasattr(response, "content") else str(response)

    return {"answer": answer, "context": context, "sources": sources}

# Smoke test
smoke = rag_chain({"question": "What is the capital of France?"})
print(f"[Smoke Test] Q: What is the capital of France?\nA: {smoke['answer']}\n")

# ---------------------------------------------------------------------------
# 3. LLM-as-a-judge helper
# ---------------------------------------------------------------------------
def judge(prompt: str, low: float = 1.0, high: float = 5.0) -> float:
    """Ask the judge LLM for a score and normalize it to 0..1."""
    try:
        resp = llm.invoke(prompt)
        content = resp.content if hasattr(resp, "content") else str(resp)
    except Exception as e:
        print(f"[Warn] judge call failed: {e}")
        return 0.0
    match = re.search(r"Score:\s*(\d+(?:\.\d+)?)", content)
    val = float(match.group(1)) if match else low
    return (val - low) / (high - low)

print("[Info] Judge helper ready.")

# ---------------------------------------------------------------------------
# 4. Evaluators: reference-based + reference-free RAG triad
# ---------------------------------------------------------------------------
correctness_instr = (
    "You are an evaluator. Score the model answer 1-5 for correctness vs the reference answer. "
    "5 = fully correct, 1 = wrong. Reply only: Score: <number>"
)

def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    q = inputs.get("question", "")
    model_ans = outputs.get("answer", "")
    ref_ans = (reference_outputs or {}).get("answer", "")
    p = correctness_instr + "\n\nQuestion: " + q + "\nReference: " + ref_ans + "\nModel Answer: " + model_ans
    return {"key": "correctness", "score": judge(p, 1, 5)}

print("[Info] Correctness evaluator (1-5) defined.")

binary_instr = "Grade the answer CORRECT or INCORRECT vs the reference. Reply only CORRECT or INCORRECT."

def binary_correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    q = inputs.get("question", "")
    model_ans = outputs.get("answer", "")
    ref_ans = (reference_outputs or {}).get("answer", "")
    p = binary_instr + "\n\nQuestion: " + q + "\nReference: " + ref_ans + "\nPredicted: " + model_ans + "\nReply: "
    try:
        resp = llm.invoke(p)
        grade = (resp.content if hasattr(resp, "content") else str(resp)).strip().upper()
    except Exception:
        grade = "INCORRECT"
    return {"key": "binary_correctness", "score": 1.0 if "CORRECT" in grade else 0.0, "comment": grade}

print("[Info] Binary CORRECT/INCORRECT grader defined.")

faithfulness_instr = (
    "Is every claim in the model answer supported ONLY by the retrieved context? "
    "Score 1-5 (5 = fully grounded, 1 = hallucinates). Reply only: Score: <number>"
)

def faithfulness(inputs: dict, outputs: dict, reference_outputs: dict = None) -> dict:
    q = inputs.get("question", "")
    model_ans = outputs.get("answer", "")
    ctx = outputs.get("context", "")
    p = faithfulness_instr + "\n\nQuestion: " + q + "\nContext: " + ctx + "\nModel Answer: " + model_ans + "\nScore: "
    return {"key": "faithfulness", "score": judge(p, 1, 5)}

answer_relevance_instr = (
    "Does the model answer address the user's question? "
    "Score 1-5 (5 = directly answers, 1 = off-topic). Reply only: Score: <number>"
)

def answer_relevance(inputs: dict, outputs: dict, reference_outputs: dict = None) -> dict:
    q = inputs.get("question", "")
    model_ans = outputs.get("answer", "")
    p = answer_relevance_instr + "\n\nQuestion: " + q + "\nModel Answer: " + model_ans + "\nScore: "
    return {"key": "answer_relevance", "score": judge(p, 1, 5)}

context_relevance_instr = (
    "Are the retrieved context chunks relevant to the question? "
    "Score 1-5 (5 = all relevant, 1 = irrelevant). Reply only: Score: <number>"
)

def context_relevance(inputs: dict, outputs: dict, reference_outputs: dict = None) -> dict:
    q = inputs.get("question", "")
    ctx = outputs.get("context", "")
    p = context_relevance_instr + "\n\nQuestion: " + q + "\nContext: " + ctx + "\nScore: "
    return {"key": "context_relevance", "score": judge(p, 1, 5)}

print("[Info] RAG triad evaluators defined: faithfulness, answer_relevance, context_relevance.")

# ---------------------------------------------------------------------------
# 5. Run evaluation (manual loop over examples)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("RUNNING EVALUATION")
print("=" * 60)

results = []
for i, ex in enumerate(examples, 1):
    question = ex["inputs"]["question"]
    reference = ex["outputs"]["answer"]

    pred = rag_chain(ex["inputs"])
    model_answer = pred.get("answer", "")
    context = pred.get("context", "")

    c = correctness(ex["inputs"], pred, ex["outputs"])
    b = binary_correctness(ex["inputs"], pred, ex["outputs"])
    f = faithfulness(ex["inputs"], pred)
    ar = answer_relevance(ex["inputs"], pred)
    cr = context_relevance(ex["inputs"], pred)

    results.append({
        "example": i,
        "question": question,
        "reference": reference,
        "model_answer": model_answer,
        "context": context,
        "correctness": c["score"],
        "binary_correctness": b["score"],
        "faithfulness": f["score"],
        "answer_relevance": ar["score"],
        "context_relevance": cr["score"],
    })

    print(f"\n--- Example {i}: {question} ---")
    safe_model = model_answer.encode("ascii", errors="replace").decode("ascii")
    print(f"Model: {safe_model[:160]}")
    print(f"Correctness: {c['score']:.2f} | Binary: {b['score']:.0f} | "
          f"Faithfulness: {f['score']:.2f} | AnswerRel: {ar['score']:.2f} | ContextRel: {cr['score']:.2f}")

# ---------------------------------------------------------------------------
# 6. Summarize results
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

n = len(results)
for metric in ["correctness", "binary_correctness", "faithfulness", "answer_relevance", "context_relevance"]:
    avg = sum(r[metric] for r in results) / n if n else 0.0
    print(f"Average {metric}: {avg:.2f} / 1.0")
print(f"Examples evaluated: {n}")

# ---------------------------------------------------------------------------
# 7. Optional: upload to LangSmith experiment
# ---------------------------------------------------------------------------
try:
    if LANGSMITH_API_KEY:
        from langsmith import Client
        from langsmith.evaluation import evaluate as ls_evaluate
        client = Client()
        dataset_name = "SimpleRAG Evaluation Dataset"
        try:
            dataset = client.create_dataset(dataset_name)
        except Exception:
            dataset = client.read_dataset(dataset_name=dataset_name)
        client.create_examples(
            dataset_id=dataset.id,
            examples=[{"inputs": e["inputs"], "outputs": e["outputs"]} for e in examples],
        )
        ls_evaluate(
            rag_chain,
            data=dataset.id,
            evaluators=[correctness, binary_correctness, faithfulness, answer_relevance, context_relevance],
            experiment_prefix="simple-rag-evaluation",
            description="RAG triad + correctness evaluation of SimpleRAG.",
        )
        print("[Info] Results also uploaded to LangSmith experiment.")
    else:
        print("[Info] LANGSMITH_API_KEY not set - skipping LangSmith upload.")
except Exception as ex:
    print(f"[Info] LangSmith upload skipped: {ex}")
