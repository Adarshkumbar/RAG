import os
import re
import sys
from dotenv import load_dotenv

# Ensure project root is on the path so `src.simplerag` is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

load_dotenv()

Groq_API_KEY = os.getenv("GROQ_API_KEY")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_TRACING = "true"

print("[Info] Environment variables loaded.")
print(f"[Info] GROQ_API_KEY set: {bool(Groq_API_KEY)}")
print(f"[Info] LANGSMITH_API_KEY set: {bool(LANGSMITH_API_KEY)}")

# ---------------------------------------------------------------------------
# 1. Define evaluation examples (passed directly to `evaluate`)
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
        "outputs": {"answer": "The boiling point of water is 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure."},
    },
    {
        "inputs": {"question": "What is the speed of light?"},
        "outputs": {"answer": "The speed of light in a vacuum is approximately 299,792 kilometers per second (186,282 miles per second)."},
    },
]

# Optionally register on LangSmith (best-effort; may not persist in this version)
try:
    from langsmith import Client
    client = Client()
    dataset_name = "Simple agent Evaluation Dataset"
    try:
        dataset = client.create_dataset(dataset_name)
        print(f"[Info] Created LangSmith dataset '{dataset_name}' id={dataset.id}")
    except Exception:
        dataset = client.read_dataset(dataset_name=dataset_name)
        print(f"[Info] Using existing LangSmith dataset '{dataset_name}' id={dataset.id}")
    client.create_examples(
        dataset_id=dataset.id,
        examples=[{"inputs": e["inputs"], "outputs": e["outputs"]} for e in examples],
    )
    print("[Info] Registered examples on LangSmith dataset.")
except Exception as ex:
    print(f"[Info] LangSmith registration skipped: {ex}")

print(f"[Info] {len(examples)} evaluation examples ready.")

# ---------------------------------------------------------------------------
# 2. Evaluators: correctness (1-5 score) + binary CORRECT/INCORRECT
# ---------------------------------------------------------------------------
from langchain_groq import ChatGroq

llm = ChatGroq(groq_api_key=Groq_API_KEY, model_name="openai/gpt-oss-20b", temperature=0.1, max_tokens=1024)
try:
    from langsmith import wrappers
    wrapped_llm = wrappers.wrap_langchain_groq(llm)
except Exception:
    wrapped_llm = llm

eval_instructions_5pt = """
    You are an AI assistant that evaluates the quality of answers provided by a model in response to user questions. Your task is to assess the correctness, relevance, and completeness of the answers based on the provided questions. Please provide a score from 1 to 5, where 1 indicates a poor answer and 5 indicates an excellent answer. Additionally, provide a brief explanation for your score.
    """

def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Score model answer 1-5 against the reference answer."""
    question = inputs.get("question", "")
    model_answer = outputs.get("answer", "")
    reference_answer = reference_outputs.get("answer", "") if reference_outputs else ""

    user_content = f"""{eval_instructions_5pt}

Question: {question}
Reference Answer: {reference_answer}
Model Answer: {model_answer}

Respond strictly in this format:
Score: <1-5>
Explanation: <brief explanation>
    """

    response = wrapped_llm.invoke(user_content)
    content = response.content if hasattr(response, "content") else str(response)

    match = re.search(r"Score:\s*([1-5])", content)
    score = int(match.group(1)) if match else 0

    return {
        "key": "correctness",
        "score": score / 5.0,
        "comment": content,
    }

print("[Info] Correctness evaluator (1-5) defined.")

# Binary CORRECT / INCORRECT grader (like the reference image)
from openai import OpenAI

openai_client = OpenAI(api_key=Groq_API_KEY, base_url="https://api.groq.com/openai/v1")

eval_instructions_binary = """
    Grade the following predicted answer with CORRECT or INCORRECT.
    """

def binary_correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Grade model answer as CORRECT or INCORRECT against the reference."""
    question = inputs.get("question", "")
    model_answer = outputs.get("answer", "")
    reference_answer = reference_outputs.get("answer", "") if reference_outputs else ""

    user_content = f"""{eval_instructions_binary}

Question: {question}
Reference Answer: {reference_answer}
Predicted Answer: {model_answer}

Respond with ONLY CORRECT or INCORRECT.
    """

    response = openai_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        temperature=0,
        messages=[
            {"role": "system", "content": eval_instructions_binary},
            {"role": "user", "content": user_content},
        ],
    )
    grade = response.choices[0].message.content.strip().upper()
    score = 1.0 if "CORRECT" in grade else 0.0

    return {
        "key": "binary_correctness",
        "score": score,
        "comment": grade,
    }

print("[Info] Binary CORRECT/INCORRECT grader defined.")

# ---------------------------------------------------------------------------
# 3. RAG chain target for LangSmith evaluation
# ---------------------------------------------------------------------------
from src.simplerag.search import RAGSearch

rag = RAGSearch(
    persist_dir="data/faiss_index",
    embedding_model_name="all-MiniLM-L6-v2",
    index_path=None,
)

def rag_chain(inputs: dict) -> dict:
    """Target function called by LangSmith for each example."""
    question = inputs.get("question", "")
    answer = rag.search_and_summarize(question, top_k=3)
    return {"answer": answer}

# Smoke test
smoke = rag_chain({"question": "What is the capital of France?"})
print(f"[Smoke Test] Q: What is the capital of France?\nA: {smoke['answer']}\n")

# ---------------------------------------------------------------------------
# 4. Run the evaluation (manual loop over examples)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("RUNNING EVALUATION")
print("=" * 60)

results = []
for i, ex in enumerate(examples, 1):
    question = ex["inputs"]["question"]
    reference = ex["outputs"]["answer"]

    # Run the RAG chain
    pred = rag_chain(ex["inputs"])
    model_answer = pred.get("answer", "")

    # Run both evaluators
    c = correctness(ex["inputs"], pred, ex["outputs"])
    b = binary_correctness(ex["inputs"], pred, ex["outputs"])

    results.append({
        "example": i,
        "question": question,
        "reference": reference,
        "model_answer": model_answer,
        "correctness_score": c["score"],
        "correctness_comment": c["comment"],
        "binary_score": b["score"],
        "binary_grade": b["comment"],
    })

    print(f"\n--- Example {i}: {question} ---")
    safe_model = model_answer.encode("ascii", errors="replace").decode("ascii")
    print(f"Model: {safe_model}")
    print(f"Correctness (0-1): {c['score']:.2f}")
    print(f"Binary: {b['comment']} ({b['score']:.0f})")

# ---------------------------------------------------------------------------
# 5. Summarize results
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

avg_correctness = sum(r["correctness_score"] for r in results) / len(results)
avg_binary = sum(r["binary_score"] for r in results) / len(results)
print(f"Average correctness (0-1): {avg_correctness:.2f}")
print(f"Average binary correctness: {avg_binary:.2f}")
print(f"Examples evaluated: {len(results)}")

# Optional: also upload to LangSmith experiment
try:
    from langsmith import Client
    from langsmith.evaluation import evaluate as ls_evaluate
    client = Client()
    dataset_name = "Simple agent Evaluation Dataset"
    dataset = client.read_dataset(dataset_name=dataset_name)

    def rag_chain_ls(inputs):
        return rag_chain(inputs)

    ls_results = ls_evaluate(
        rag_chain_ls,
        data=dataset.id,
        evaluators=[correctness, binary_correctness],
        experiment_prefix="simple-rag-evaluation",
        description="Correctness evaluation of SimpleRAG.",
    )
    print("[Info] Results also uploaded to LangSmith experiment.")
except Exception as ex:
    print(f"[Info] LangSmith upload skipped: {ex}")
