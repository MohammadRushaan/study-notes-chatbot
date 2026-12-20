# Study-Notes Chatbot

A Retrieval-Augmented Generation (RAG) assistant that indexes Data Structures and Algorithms (DSA) lecture slides and answers study questions with exact source and page citations.

## Week 4: Chat App & Deployment

- **What I built:** A deployed **Streamlit** web interface (`app.py`) wrapping the Week 1–3 RAG pipeline into a usable chat application with persistent message history, expandable source citations under every answer, a sidebar PDF upload button for chatting with custom documents on the fly, and free public deployment on **Streamlit Community Cloud**.
- **Live App:** [Study-Notes RAG Chatbot](https://study-notes-chatbot-lwiawkzuvnb5mesxmpn9gq.streamlit.app/)
- **Source Code:** Root `app.py` and `requirements.txt` (kept at the repository root so Streamlit Community Cloud can detect and build the app automatically).
- **How to run locally:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  streamlit run app.py
  ```
- **API Key Hygiene:** Uses dual-mode secret loading in `get_gemini_api_key()`. On Streamlit Community Cloud, it reads `st.secrets["GEMINI_API_KEY"]` from the encrypted dashboard Secrets manager; locally, it falls back to `os.getenv("GEMINI_API_KEY")` loaded from `.env` via `python-dotenv`. `.env` remains in `.gitignore` so secrets are never committed to GitHub.
- **Key Features & Checklist Status:**

| Feature | Implementation | Status |
| :--- | :--- | :--- |
| Chat App with Message History | `st.chat_message`, `st.chat_input`, and `st.session_state.messages` | Done |
| Expandable Source Citations | `st.expander("View Sources ...")` showing top cosine score, guardrail flag, PDF filename, page number, and chunk text | Done |
| Document Upload Button | Sidebar `st.file_uploader` reading PDF bytes in memory via `io.BytesIO`, running Week 1 cleaning/chunking and Week 2 FAISS indexing | Done |
| Live Deployment | Publicly deployed on Streamlit Community Cloud (`app.py` + lean `requirements.txt`) | Done |

- **Demo Video & Screenshots:** Add your ~60-second screen recording (or link) and screenshots inside `week4/` showing:
  1. An in-scope DSA question with **View Sources** expanded.
  2. An out-of-scope question (e.g., "capital of france") returning `"Not in the notes."` with `Guardrail: True`.
  3. Uploading a custom PDF in the sidebar and querying it immediately.
- **What was hard and how I fixed it:**
  1. **Streamlit reruns wiping state:** Because Streamlit re-executes `app.py` from top to bottom on every interaction, chat messages and uploaded PDFs originally reset on each click. Stored `messages`, `active_chunks`, `active_index`, and `last_uploaded_name` in `st.session_state`.
  2. **Slow reload times:** Re-loading `all-MiniLM-L6-v2` and encoding 82 chunks on every message made the UI sluggish. Decorated `load_embed_model()` and `load_default_knowledge_base()` with `@st.cache_resource` so heavy assets load once per session.
  3. **Local vs. Cloud secrets:** Cloud deployments do not have a local `.env` file. Added a `try/except` lookup that checks `st.secrets` first and safely falls back to `os.getenv("GEMINI_API_KEY")` locally.

### Tools
Python 3.13, `streamlit`, `google-genai` (`gemini-3.5-flash-lite`), `python-dotenv`, `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`, `pypdf`, `numpy`, `io.BytesIO`, Streamlit Community Cloud, VS Code, Git/GitHub

### How It Works
1. **Dual-Mode Configuration (`st.secrets` + `python-dotenv`):**
   `get_gemini_api_key()` checks Streamlit Cloud's Secrets store first and falls back to the root `.env` file locally, failing early with `st.error()` and `st.stop()` if no key is present.
2. **Cached Knowledge Base (`@st.cache_resource`):**
   `load_embed_model()` loads `all-MiniLM-L6-v2` once, and `load_default_knowledge_base()` reads `week1/chunks_output.json` (82 chunks), computes normalized `float32` embeddings, and builds the `faiss.IndexFlatIP` index once per session.
3. **In-Memory PDF Upload Pipeline (`process_uploaded_pdf`):**
   When a user uploads a PDF in the sidebar, `io.BytesIO(uploaded_file.getvalue())` lets `pypdf.PdfReader` parse the file directly in RAM without saving temp files to disk. It runs the exact Week 1 regex cleaning (`clean_text`) and sliding-window chunking (350 words, 50-word overlap), builds a new FAISS index, and swaps it into `st.session_state`.
4. **Grounded Chat Loop & Expandable Sources:**
   On every prompt from `st.chat_input`, `app.py` appends the user message to `st.session_state.messages`, calls the Week 3 `answer_question()` pipeline (`score_threshold=0.35`, `temperature=0.0`, `gemini-3.5-flash-lite`), renders the Markdown response, and attaches a collapsible `st.expander` displaying all retrieved chunks, scores, and source metadata.