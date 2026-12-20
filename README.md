# Study-Notes RAG Chatbot

A Retrieval-Augmented Generation (RAG) study assistant that ingests Data Structures and Algorithms (DSA) lecture slide PDFs, indexes them for semantic search, and answers study questions grounded strictly in the notes with exact PDF and page citations.

- **Live App:** [Study-Notes RAG Chatbot](https://study-notes-chatbot-lwiawkzuvnb5mesxmpn9gq.streamlit.app/)
- **Engineering Field Guide & Revision Book:** [View Full Guide (v1.3)](https://docs.google.com/document/d/1EiLRu9EfIeRWf5NQt8rKzoaukFuXWTsCCQUgA1IPh_M/edit?usp=drivesdk)
- **Built by:** Mohammad Rushaan (ZHCET, Aligarh Muslim University | Altrion Academy Winter Cohort 01 — ML Track)

---

## Features

- **PDF Ingestion & Sliding-Window Chunking:** Extracts text from 10 PowerPoint-exported DSA lecture PDFs using `pypdf`, strips slide noise with regex (Wingdings bullets, isolated slide numbers, export dates), and builds **82 overlapping chunks** (`350` words per chunk, `50`-word overlap) tagged with `source`, `page`, and `word_count`.
- **Semantic Search & Lexical Baseline:** Encodes chunks into 384-dimensional unit vectors using `all-MiniLM-L6-v2` and indexes them in `faiss.IndexFlatIP(384)`, benchmarked against a `TF-IDF` keyword baseline (`82 × 1990` sparse matrix) on 15 DSA test questions.
- **Grounded Q&A with Dual-Layer Guardrails:**
  - **Layer 1 (Similarity Gate):** Blocks off-topic queries with cosine similarity `< 0.35` before calling the LLM API (returns `"Not in the notes."`).
  - **Layer 2 (Prompt Refusal):** Instructs `gemini-3.5-flash-lite` (`temperature=0.0`) to answer strictly from retrieved chunks with exact `Sources:` citations and refuse uncovered in-domain topics.
- **Interactive Streamlit Web App:**
  - Persistent multi-turn chat history (`st.session_state.messages`).
  - Collapsible **View Sources** expander under every answer showing top cosine score, guardrail status, PDF filename, page number, and chunk text.
  - **Sidebar PDF Upload:** Upload any custom PDF and query it immediately using in-memory processing (`io.BytesIO`, no temp files written to disk).
  - Resource caching (`@st.cache_resource`) so the embedding model and default 82-chunk FAISS index load once per session.

---

## Architecture Pipeline

```text
10 DSA Lecture PDFs
        │
        ▼
[Week 1] pypdf + Regex Cleaning + Sliding-Window Chunking (350w / 50w overlap)
        │
        ▼
week1/chunks_output.json (82 metadata-tagged chunks)
        │
        ├──────────────────────────────┐
        ▼                              ▼
[Week 2A] all-MiniLM-L6-v2      [Week 2B] TfidfVectorizer
- (82, 384) float32             • (82, 1990) sparse matrix
- FAISS IndexFlatIP(384)        • cosine_similarity()
        │                              │
        └──────────────┬───────────────┘
                       ▼
        Hit@3 Eval (15 DSA Questions): FAISS 100% vs TF-IDF 93.3%
                       │
                       ▼
[Week 3] Dual-Layer Guardrails + Grounded Generation
- Gate: top_score < 0.35 ──► "Not in the notes." (zero API call)
- LLM: gemini-3.5-flash-lite (temp=0.0) + PDF/Page citations
- Eval: 13/15 (86.7%) Correct | 3/3 (100%) Out-of-Scope Blocked
                       │
                       ▼
[Week 4] Streamlit Web App (app.py + Streamlit Community Cloud)
- st.session_state | @st.cache_resource | st.expander | io.BytesIO PDF upload
```

---

## Results & Benchmarks

### Week 2 — Retrieval Benchmark (Hit@3, 15 DSA Questions)

| Method | Raw Run (before hyphen fix) | After `"2- Algorithm.pdf"` Fix |
| :--- | :--- | :--- |
| Embeddings (FAISS — `all-MiniLM-L6-v2`) | 14/15 (93.3%) | 15/15 (100.0%) |
| Keyword Baseline (TF-IDF) | 13/15 (86.7%) | 14/15 (93.3%) |

**Key proof point:** On *"How do you cut the search space in half in a sorted array?"*, FAISS captured the semantic meaning and hit, while TF-IDF missed due to lack of exact keyword overlap.

### Week 3 — End-to-End RAG Evaluation (12 In-Scope + 3 Out-of-Scope)

| Metric | v1 (Strict Prompt) | v2 (Synthesizing Prompt) |
| :--- | :--- | :--- |
| Correct | 11/15 (73.3%) | 13/15 (86.7%) |
| Partial | 0/15 | 0/15 |
| Wrong (False Refusal) | 4/15 | 2/15 (Q3 & Q11) |
| Out-of-Scope Guardrail | 3/3 (100%) | 3/3 (100%) |

---

## Repository Structure

```text
study-notes-chatbot/
├── app.py                   # Week 4 Streamlit chat app (root entrypoint for deployment)
├── requirements.txt         # Lean dependencies for Streamlit Community Cloud
├── .gitignore               # Excludes .env, .venv, and cache files
├── week1/
│   ├── sample_notes/        # 10 DSA lecture slide PDFs
│   ├── prepare_notes.py     # PDF extraction, regex cleaning, and chunking
│   ├── chunks_output.json   # 82 clean, overlapping chunks with metadata
│   └── README.md
├── week2/
│   ├── retrieval.py         # FAISS vs. TF-IDF retrieval & Hit@3 benchmark
│   └── README.md
├── week3/
│   ├── qa_rag.py            # Grounded Gemini Q&A pipeline & dual-layer guardrails
│   ├── evaluate.py          # 15-question evaluation harness
│   ├── eval_results.json    # Saved evaluation outputs
│   └── README.md
└── week4/
    └── README.md            # Deployment notes, screenshots, and demo details
```

---

## Tech Stack

- **Language & Env:** Python 3.13, VS Code, `.venv`
- **PDF & Text Processing:** `pypdf`, `re`, `pathlib`, `json`, `io.BytesIO`
- **Embeddings & Search:** `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu` (`IndexFlatIP`), `scikit-learn` (`TfidfVectorizer`), `numpy`
- **LLM & Secrets:** `google-genai` (`gemini-3.5-flash-lite`), `python-dotenv`, `st.secrets`
- **Web UI & Hosting:** `streamlit`, Streamlit Community Cloud

---

## Quick Start (Run Locally)

1. **Clone the repository**
   ```bash
   git clone [https://github.com/MohammadRushaan/study-notes-chatbot.git](https://github.com/MohammadRushaan/study-notes-chatbot.git)
   cd study-notes-chatbot
   ```

2. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Set up your API key**
   Create a `.env` file in the root directory (already listed in `.gitignore`):
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

5. **Run the Streamlit app**
   ```powershell
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

---

## API Key & Deployment Security

`app.py` uses dual-mode secret loading in `get_gemini_api_key()`:

- **Cloud (Streamlit Community Cloud):** Reads `st.secrets["GEMINI_API_KEY"]` from the encrypted dashboard Secrets manager.
- **Local:** Falls back to `os.getenv("GEMINI_API_KEY")` loaded from `.env` via `python-dotenv`.

`.env` is tracked in `.gitignore` so API keys are never committed to GitHub.

---

## Future Improvements

- Hybrid Search (BM25 + FAISS) merged via Reciprocal Rank Fusion (RRF) for rare acronyms and formulas.
- Cross-Encoder Reranking (`k=3` → `k=5`) to fix chunk-split misses (e.g., Big O & Threaded Binary Tree).
- Layout-Aware Parsing & OCR (PyMuPDF, PaddleOCR, or Vision-Language Models) for diagram-heavy slides.
- Streaming Responses & Chat Export (`st.write_stream()` + Markdown download button).
- Multi-PDF Upload & Persistent Vector Store (ChromaDB or Qdrant).

---

## Author

Mohammad Rushaan — B.Tech in Artificial Intelligence, ZHCET, Aligarh Muslim University