import io          # Lets us treat raw uploaded PDF bytes in RAM like a file object
import json        # Reads week1/chunks_output.json into Python dicts/lists
import os          # Reads environment variables (GEMINI_API_KEY) safely
import re          # Regex for cleaning slide symbols, numbers, and dates
from pathlib import Path  # Cross-platform path handling (works on Windows & Linux Cloud)

import faiss       # Vector similarity search library (IndexFlatIP)
import numpy as np # Converts embeddings to float32 arrays required by FAISS
import streamlit as st  # Web UI framework that turns Python scripts into interactive apps
from dotenv import load_dotenv  # Loads KEY=VALUE pairs from local .env into os.environ
from google import genai        # Official Gemini API SDK
from google.genai import types  # Config classes (GenerateContentConfig) for Gemini
from pypdf import PdfReader     # Extracts text page-by-page from uploaded PDFs
from sentence_transformers import SentenceTransformer  # Loads all-MiniLM-L6-v2 embeddings

# ---------------------------------------------------------
# 1. Page Config & API Key Loading (Local .env + Cloud Secrets)
# ---------------------------------------------------------
# Must be the FIRST Streamlit command in the file. Sets browser tab title, icon, and layout.
st.set_page_config(
    page_title="DSA Study-Notes Chatbot",
    page_icon="📚",
    layout="wide",  # Uses full browser width so long answers & expandable chunks look clean
)

# Locate .env in the same root folder as app.py: .../study-notes-chatbot/.env
# On Streamlit Cloud this file won't exist (since .env is in .gitignore), and load_dotenv()
# simply does nothing without crashing.
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(env_path)

def get_gemini_api_key():
    # Dual-source lookup so the EXACT same code works both locally and in the cloud:
    # 1. On Streamlit Cloud: reads from the dashboard's encrypted "Secrets" box (st.secrets).
    # 2. Locally in VS Code: falls back to os.getenv("GEMINI_API_KEY") loaded from .env.
    # The try/except prevents an error when no .streamlit/secrets.toml file exists locally.
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY")

api_key = get_gemini_api_key()
# Fail early with a clear UI error instead of letting the app crash on the first user question.
if not api_key:
    st.error("GEMINI_API_KEY not found! Add it to `.env` locally or Streamlit Cloud Secrets.")
    st.stop()  # Halts script execution cleanly in Streamlit

# Initialize authenticated Gemini client and pin the model validated in Week 3.
client = genai.Client(api_key=api_key)
MODEL_ID = "gemini-3.5-flash-lite"

# Same grounded system instruction from Week 3 (v2 prompt: 86.7% accuracy, 100% guardrail).
# Rule 1 allows synthesizing bullet fragments across chunks (fixed Q1 & Q7 false refusals).
# Rule 3 enforces strict refusal when the notes genuinely don't cover the topic.
SYSTEM_INSTRUCTION = """You are a grounded study-notes assistant.
Follow these rules:
1. Answer the user's question using ONLY the provided context chunks. You may synthesize bullet fragments and related facts that appear across the chunks.
2. Do NOT use outside knowledge or invent details not present in the context.
3. If the context does not contain information related to the question at all, respond strictly with:
   Not in the notes.
4. Otherwise, give a clear, concise answer and end with a Sources section formatted exactly like:
   Sources:
   - <filename> (Page <page_number>)"""

# ---------------------------------------------------------
# 2. Cached Heavy Resources (Loaded ONCE per app session)
# ---------------------------------------------------------
# CRITICAL STREAMLIT CONCEPT:
# Streamlit re-runs this entire file from top to bottom on EVERY user click or message.
# Without @st.cache_resource, loading all-MiniLM-L6-v2 and encoding 82 chunks would happen
# on every single message, making the app slow. This decorator caches them in memory once.
@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_default_knowledge_base():
    # Builds the relative path to Week 1's output: .../study-notes-chatbot/week1/chunks_output.json
    chunks_path = Path(__file__).resolve().parent / "week1" / "chunks_output.json"
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Reuse the cached embedding model to convert all 82 chunks into 384-D unit vectors.
    model = load_embed_model()
    texts = [c["text"] for c in chunks]  # Keep strict index alignment: texts[i] <-> chunks[i]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype="float32")  # FAISS C++ backend requires float32

    # IndexFlatIP = exact Inner Product; equals cosine similarity because vectors are normalized.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return chunks, index

embed_model = load_embed_model()
default_chunks, default_index = load_default_knowledge_base()

# ---------------------------------------------------------
# 3. Week 1 Cleaning & Chunking Helpers (For Uploaded PDFs)
# ---------------------------------------------------------
def clean_text(raw_text: str) -> str:
    # Exact same regex cleaning logic from Week 1:
    # Strip Wingdings/private-use PowerPoint bullets (\uf000-\uf0ff) and common bullet glyphs.
    text = re.sub(r"[\uf000-\uf0ff•▪▸►◆]", " ", raw_text)
    cleaned_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue  # Skip empty lines
        if stripped.isdigit():
            continue  # Skip isolated slide numbers (e.g., "14")
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", stripped):
            continue  # Skip slide export dates (e.g., "8/8/2026")
        cleaned_lines.append(stripped)
    # Collapse multiple spaces/newlines into single spaces for clean embedding tokens.
    return re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()

def process_uploaded_pdf(uploaded_file, chunk_size: int = 350, overlap: int = 50):
    # Streamlit gives us the uploaded file as raw bytes in memory.
    # io.BytesIO wraps those bytes so pypdf.PdfReader can read it WITHOUT saving to disk.
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    new_chunks = []
    current_words = []
    start_page = 1

    # enumerate(..., start=1) gives human-friendly 1-based page numbers for citations.
    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""  # Handle image-only slides that return None
        cleaned = clean_text(raw)
        if not cleaned:
            continue

        words = cleaned.split()
        # Record the page where this chunk BEGINS so citations point accurately.
        if not current_words:
            start_page = page_num
        current_words.extend(words)

        # Rolling window: whenever the buffer reaches 350 words, save a chunk
        # and keep the last 50 words as overlap so sentences aren't cut in half.
        while len(current_words) >= chunk_size:
            chunk_words = current_words[:chunk_size]
            new_chunks.append({
                "source": uploaded_file.name,
                "page": start_page,
                "word_count": len(chunk_words),
                "text": " ".join(chunk_words),
            })
            current_words = current_words[chunk_size - overlap:]
            start_page = page_num

    # Flush any leftover words (< 350) at the end of the PDF so no notes are lost.
    if current_words:
        new_chunks.append({
            "source": uploaded_file.name,
            "page": start_page,
            "word_count": len(current_words),
            "text": " ".join(current_words),
        })

    # Safety guard: if the PDF was scanned images with no selectable text, return None.
    if not new_chunks:
        return None, None

    # Build a brand-new FAISS index in RAM specifically for this uploaded PDF.
    texts = [c["text"] for c in new_chunks]
    embeddings = embed_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return new_chunks, index

# ---------------------------------------------------------
# 4. RAG Retrieval & Generation Helpers (From Week 3)
# ---------------------------------------------------------
def retrieve_chunks(query: str, chunks, index, k: int = 3):
    # Prevent crash if a user uploads a tiny 1-page PDF with only 1 or 2 chunks (where k=3 > ntotal).
    k = min(k, index.ntotal)

    # Encode the single query string into a normalized (1, 384) float32 vector.
    query_vec = embed_model.encode([query], normalize_embeddings=True)
    query_vec = np.array(query_vec, dtype="float32")

    # scores[0] = similarity scores sorted high -> low; indices[0] = matching chunk positions.
    scores, indices = index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "score": float(score),  # Convert NumPy float32 to standard Python float
            "source": chunks[idx]["source"],
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
        })
    return results

def format_context(retrieved_chunks):
    # Attaches [Chunk i | Source | Page] headers so Gemini knows what to cite in Sources:.
    blocks = []
    for i, c in enumerate(retrieved_chunks, start=1):
        blocks.append(
            f"[Chunk {i} | Source: {c['source']} | Page: {c['page']}]\n{c['text']}"
        )
    return "\n\n".join(blocks)

def answer_question(query: str, chunks, index, k: int = 3, score_threshold: float = 0.35):
    top_chunks = retrieve_chunks(query, chunks, index, k=k)
    top_score = top_chunks[0]["score"]  # Highest similarity score (FAISS sorts descending)

    # Layer 1 Guardrail: skip Gemini API entirely if even the best chunk scores < 0.35.
    # Saves API quota and blocks clearly off-topic questions like "capital of France".
    if top_score < score_threshold:
        return {
            "answer": "Not in the notes.",
            "top_score": round(top_score, 4),
            "guardrail_triggered": True,
            "sources": top_chunks,
        }

    # Layer 2: Format context + send to Gemini with temperature=0.0 for deterministic answers.
    context_text = format_context(top_chunks)
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
        ),
    )

    return {
        "answer": response.text.strip(),
        "top_score": round(top_score, 4),
        "guardrail_triggered": False,
        "sources": top_chunks,
    }

# ---------------------------------------------------------
# 5. Session State Initialization
# ---------------------------------------------------------
# st.session_state behaves like a per-user dictionary that SURVIVES Streamlit reruns.
# If we used normal Python variables, chat history & uploaded PDFs would wipe on every click.
if "messages" not in st.session_state:
    st.session_state.messages = []  # Stores list of {"role", "content", "sources", ...}
if "active_chunks" not in st.session_state:
    st.session_state.active_chunks = default_chunks  # Currently active chunk list
if "active_index" not in st.session_state:
    st.session_state.active_index = default_index    # Currently active FAISS index
if "active_kb_name" not in st.session_state:
    st.session_state.active_kb_name = "Default DSA Lecture Notes (10 PDFs, 82 chunks)"
if "last_uploaded_name" not in st.session_state:
    # Tracks filename so Streamlit doesn't re-embed the same PDF on every single chat message!
    st.session_state.last_uploaded_name = None

# ---------------------------------------------------------
# 6. Sidebar: Document Upload & Controls
# ---------------------------------------------------------
with st.sidebar:
    st.title("📚 Study-Notes RAG")
    st.caption(f"**Active Notes:** {st.session_state.active_kb_name}")
    st.divider()

    st.subheader("Upload Your Own PDF")
    uploaded_file = st.file_uploader(
        "Upload a lecture PDF to chat with it immediately:",
        type=["pdf"],
    )

    # Only re-process if the user uploaded a file AND it's a NEW filename.
    if uploaded_file is not None and uploaded_file.name != st.session_state.last_uploaded_name:
        with st.spinner(f"Chunking & indexing {uploaded_file.name}..."):
            new_chunks, new_index = process_uploaded_pdf(uploaded_file)
            if new_chunks is None:
                st.warning("Could not extract readable text from that PDF.")
            else:
                # Swap the active knowledge base in session_state and clear old chat messages
                # so answers don't mix old DSA chat history with the new uploaded PDF.
                st.session_state.active_chunks = new_chunks
                st.session_state.active_index = new_index
                st.session_state.active_kb_name = (
                    f"{uploaded_file.name} ({len(new_chunks)} chunks)"
                )
                st.session_state.last_uploaded_name = uploaded_file.name
                st.session_state.messages = []
                st.success(f"Indexed {len(new_chunks)} chunks from {uploaded_file.name}!")

    st.divider()
    # Reset button restores the cached Week 1/2 DSA lecture notes instantly.
    if st.button("Reset to Default DSA Notes", use_container_width=True):
        st.session_state.active_chunks = default_chunks
        st.session_state.active_index = default_index
        st.session_state.active_kb_name = "Default DSA Lecture Notes (10 PDFs, 82 chunks)"
        st.session_state.last_uploaded_name = None
        st.session_state.messages = []
        st.rerun()  # Immediately refreshes UI with clean state

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------
# 7. Main Chat Interface
# ---------------------------------------------------------
st.title("Study-Notes RAG Chatbot")
st.write("Ask questions grounded strictly in your lecture notes with exact PDF & page citations.")

# Step A: Re-render all past messages stored in session_state so history stays visible.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # For assistant replies, add a collapsible expander showing the exact chunks retrieved.
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(
                f"View Sources (Top score: {msg['top_score']} | Guardrail: {msg['guardrail_triggered']})"
            ):
                for i, src in enumerate(msg["sources"], start=1):
                    st.markdown(
                        f"**Chunk {i}:** `{src['source']}` (Page {src['page']}) — *Score: {src['score']:.4f}*"
                    )
                    st.caption(src["text"])
                    if i < len(msg["sources"]):
                        st.divider()

# Step B: Wait for a new message from the bottom chat input box.
# The walrus operator (:=) assigns the typed string to `prompt` AND checks it's not empty.
if prompt := st.chat_input("Ask a question about your notes..."):
    # 1. Save and immediately display the user's message.
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Run RAG pipeline inside an assistant chat bubble with a loading spinner.
    with st.chat_message("assistant"):
        with st.spinner("Searching notes & generating grounded answer..."):
            result = answer_question(
                prompt,
                st.session_state.active_chunks,
                st.session_state.active_index,
            )

        st.markdown(result["answer"])
        # Display expandable source chunks under the newly generated answer.
        with st.expander(
            f"View Sources (Top score: {result['top_score']} | Guardrail: {result['guardrail_triggered']})"
        ):
            for i, src in enumerate(result["sources"], start=1):
                st.markdown(
                    f"**Chunk {i}:** `{src['source']}` (Page {src['page']}) — *Score: {src['score']:.4f}*"
                )
                st.caption(src["text"])
                if i < len(result["sources"]):
                    st.divider()

    # 3. Persist the assistant's reply + source metadata so it survives the next rerun.
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "top_score": result["top_score"],
        "guardrail_triggered": result["guardrail_triggered"],
    })