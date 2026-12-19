# Study-Notes Chatbot

A Retrieval-Augmented Generation (RAG) assistant that indexes Data Structures and Algorithms (DSA) lecture slides and answers study questions with exact source and page citations.

## Week 3: Answer with Sources

- **What I built:** A grounded Q&A generation and evaluation pipeline (`qa_rag.py` and `evaluate.py`) that connects the Week 2 FAISS retriever to the **Gemini API** (`gemini-3.5-flash-lite`), answers questions strictly from the Top 3 retrieved chunks with exact PDF and page citations, returns `"Not in the notes."` via a dual-layer guardrail when nothing relevant is found, and evaluates 15 answers (12 in-scope DSA + 3 out-of-scope) as `Correct`, `Partial`, or `Wrong`.

- **How to run it:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  cd week3
  python qa_rag.py      # Quick 2-question sanity test
  python evaluate.py    # Full 15-question eval -> saves eval_results.json
  ```

- **API Key Hygiene:** `GEMINI_API_KEY` is stored in a root `.env` file loaded at runtime via `python-dotenv` (`os.getenv("GEMINI_API_KEY")`). `.env` is listed in `.gitignore` so secrets are never committed to GitHub.

- **Results (Before vs. After Prompt Tuning):**
  Iterated on `SYSTEM_INSTRUCTION` after the initial run showed 4 false refusals from an overly strict prompt. Allowing the LLM to synthesize bullet fragments across retrieved chunks lifted accuracy from 73.3% to 86.7%, while keeping the out-of-scope guardrail at 100% (3/3).

| Metric | v1 (Strict Prompt) | v2 (Synthesizing Prompt) |
| :--- | :--- | :--- |
| **Correct** | 11/15 (73.3%) | 13/15 (86.7%) |
| **Partial** | 0/15 | 0/15 |
| **Wrong (False Refusal)** | 4/15 | 2/15 (Q3 & Q11) |
| **Out-of-Scope Guardrail** | 3/3 (100%) | 3/3 (100%) |

- **15-Question Evaluation Table (v2):**

| # | Question | Top Score | Guardrail Triggered | Top Retrieved Source | Grade | Notes |
| :---: | :--- | :---: | :---: | :--- | :---: | :--- |
| 1 | What is the main objective of studying data structures? | 0.6145 | No | `1- Introduction DSA.pdf` (p.23) | Correct | Synthesized course objective; cited p.1 |
| 2 | How is an algorithm defined in terms of well-defined instructions? | 0.5692 | No | `2- Algorithm.pdf` (p.1) | Correct | Clear definition + exact citation |
| 3 | What is Big O notation used for when analyzing running time? | 0.5533 | No | `3- Algorithmic Complexity.pdf` (p.18) | Wrong | False refusal (likely chunk-split or diagram gap) |
| 4 | How do you measure time and space efficiency of an algorithm? | 0.6820 | No | `3- Algorithmic Complexity.pdf` (p.1) | Correct | Time & space complexity breakdown + citation |
| 5 | How are elements stored in contiguous memory locations in an array? | 0.5962 | No | `5- Linked Lists.pdf` (p.1) | Correct | Accurate + consistent `Sources:` format |
| 6 | What is a linked list and how do nodes connect to each other? | 0.5531 | No | `5- Linked Lists.pdf` (p.10) | Correct | Clear node/pointer explanation + p.1 citation |
| 7 | Why can you only move sequentially one node at a time in a linked list? | 0.5729 | No | `8- Tree.pdf` (p.70) | Correct | Synthesized non-contiguous/pointer logic across chunks |
| 8 | How does a stack follow the LIFO principle? | 0.6201 | No | `1- Introduction DSA.pdf` (p.18) | Correct | Cited both `1- Introduction DSA.pdf` & `6- Stacks.pdf` |
| 9 | How does a queue work with FIFO insertion and deletion? | 0.6598 | No | `6- Queue.pdf` (p.1) | Correct | Accurate FRONT/REAR explanation + citations |
| 10 | What is a hash function and how are collisions handled? | 0.5269 | No | `7- Hashing.pdf` (p.8) | Correct | Covered chaining & open addressing + 3 citations |
| 11 | What is a threaded binary tree? | 0.7123 | No | `8- Tree.pdf` (p.62) | Wrong | False refusal despite highest cosine score (0.7123) |
| 12 | How are vertices and edges represented in a graph? | 0.5530 | No | `9- Graph.pdf` (p.1) | Correct | Covered G(V,E), adjacency matrix & lists |
| 13 | What is the capital of France? *(out-of-scope)* | 0.1013 | Yes | `6- Stacks.pdf` (p.26) | Correct | Blocked by `< 0.35` threshold gate |
| 14 | Explain how Red-Black Trees rebalance during insertion. *(out-of-scope)* | 0.5065 | No | `8- Tree.pdf` (p.107) | Correct | Passed threshold; refused by LLM prompt guardrail |
| 15 | How do you write a Dockerfile for a FastAPI app? *(out-of-scope)* | 0.1263 | Yes | `3- Algorithmic Complexity.pdf` (p.1) | Correct | Blocked by `< 0.35` threshold gate |

- **What was hard and how I fixed it:**
  1. **Model deprecation (404 NOT_FOUND):** `models/gemini-2.5-flash` was unavailable to new API keys, so I updated `MODEL_ID` to `"gemini-3.5-flash-lite"`.
  2. **Over-strict grounding prompt (false refusals):** My initial `SYSTEM_INSTRUCTION` caused Gemini to reply `"Not in the notes."` on 4 in-scope questions whose definitions were spread across slide bullet fragments. Softening Rule 1 to explicitly allow synthesizing bullet fragments across chunks jumped accuracy from 11/15 to 13/15 without hurting the 3/3 out-of-scope guardrail.

## Tools

Python 3.13, `google-genai` (`gemini-3.5-flash-lite`), `python-dotenv`, `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`, `numpy`, `json`, `pathlib`, VS Code, Git/GitHub

## How It Works

1. **Secure API Initialization (`dotenv`, `google.genai`):**
   `Path(__file__).resolve().parent.parent / ".env"` locates the root `.env` file regardless of working directory. `load_dotenv()` loads `GEMINI_API_KEY` into the environment, and `genai.Client(api_key=api_key)` initializes the Gemini client without ever hardcoding secrets.

2. **Reusing Week 1 Chunks & Week 2 FAISS Index:**
   `qa_rag.py` loads the 82 chunks from `../week1/chunks_output.json`, re-encodes them with `all-MiniLM-L6-v2` (`normalize_embeddings=True`, `float32`), and builds a `faiss.IndexFlatIP` index so `retrieve_chunks(query, k=3)` returns the Top 3 matches with score, source, page, and text.

3. **Context Formatting (`format_context`):**
   Wraps each retrieved chunk in a labeled header (`[Chunk i | Source: <file> | Page: <page>]`) so the LLM can accurately attribute every fact it uses in its final `Sources:` block.

4. **Dual-Layer Guardrail (`answer_question`):**
   - **Layer 1 — Cosine Threshold Gate (`score_threshold=0.35`):** Checks `top_chunks[0]["score"]` before calling the API. Clearly irrelevant queries (e.g., `"capital of France"`, 0.1013; `"Dockerfile for FastAPI"`, 0.1263) return `"Not in the notes."` immediately with zero API cost.
   - **Layer 2 — Grounded System Prompt (`temperature=0.0`):** In-domain queries not covered in the slides (e.g., `"Red-Black Trees"`, 0.5065) pass the threshold gate, get inspected by Gemini, and are refused by the prompt rules with `"Not in the notes."`.

5. **Automated 15-Question Evaluation (`evaluate.py`):**
   Imports `answer_question` from `qa_rag.py`, loops over 12 in-scope DSA questions and 3 out-of-scope questions with a 2-second delay for rate-limit safety, and logs full responses, scores, and guardrail flags to `week3/eval_results.json`.

   