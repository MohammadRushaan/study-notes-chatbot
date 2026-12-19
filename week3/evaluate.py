import json
import time
from pathlib import Path

from qa_rag import answer_question

# ---------------------------------------------------------
# 15 Evaluation Questions (12 in-scope DSA + 3 out-of-scope)
# ---------------------------------------------------------
eval_questions = [
    # In-scope (from your 10 DSA lecture PDFs)
    "What is the main objective of studying data structures?",
    "How is an algorithm defined in terms of well-defined instructions?",
    "What is Big O notation used for when analyzing running time?",
    "How do you measure time and space efficiency of an algorithm?",
    "How are elements stored in contiguous memory locations in an array?",
    "What is a linked list and how do nodes connect to each other?",
    "Why can you only move sequentially one node at a time in a linked list?",
    "How does a stack follow the LIFO principle?",
    "How does a queue work with FIFO insertion and deletion?",
    "What is a hash function and how are collisions handled?",
    "What is a threaded binary tree?",
    "How are vertices and edges represented in a graph?",
    # Out-of-scope (should trigger "Not in the notes.")
    "What is the capital of France?",
    "Explain how Red-Black Trees rebalance during insertion.",
    "How do you write a Dockerfile for a FastAPI app?",
]

results = []

for i, q in enumerate(eval_questions, start=1):
    print(f"[{i}/{len(eval_questions)}] Asking: {q}")
    res = answer_question(q)
    results.append(res)
    # Small pause to stay well inside free-tier rate limits
    time.sleep(2)

# Save full results to JSON so you can grade each one as Correct / Partial / Wrong
out_path = Path(__file__).resolve().parent / "eval_results.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nSaved {len(results)} results to {out_path}")