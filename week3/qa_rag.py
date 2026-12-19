import json
import os
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------
# 1. Load API key safely from ../.env (never hardcode keys)
# ---------------------------------------------------------
# Path(__file__) is this script's exact path: .../study-notes-chatbot/week3/qa_rag.py
# .resolve() turns it into a full absolute path.
# .parent goes up one folder to .../week3/
# .parent.parent goes up another folder to .../study-notes-chatbot/
# / ".env" joins the filename cleanly on Windows, Mac, or Linux.

env_path = Path(__file__).resolve().parent.parent / ".env"

# Reads KEY=VALUE lines from .env and temporarily loads them into os.environ
# so your script can read them without the key ever touching your Python file.

load_dotenv(env_path)

# Safely fetch the key. Returns None instead of crashing immediately if missing.

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Check your .env file in the repo root.")

# Create the Gemini API client object authenticated with your key.
client = genai.Client(api_key=api_key)

# Model choice: fast, free-tier friendly model ideal for Q&A over short context.
MODEL_ID = "gemini-3.5-flash-lite"

# ---------------------------------------------------------
# 2. Load Week 1 chunks & rebuild Week 2 FAISS index
# ---------------------------------------------------------

# Navigate up from week3/ to the repo root, then into week1/chunks_output.json.
chunks_path = Path(__file__).resolve().parent.parent / "week1" / "chunks_output.json"

# Open in read mode ("r") with UTF-8 encoding so symbols/math characters don't break.
# `chunks` is a Python list of 82 dictionaries: {"source", "page", "word_count", "text"}.
with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Pull just the "text" string out of each dictionary into a flat list of 82 strings.
# CRITICAL: Keep the order identical so texts[i] always belongs to chunks[i].

texts = [chunk["text"] for chunk in chunks]
print(f"Loaded {len(chunks)} chunks from {chunks_path.name}")

# Load the EXACT same embedding model used in Week 2.
# (If you used a different model, the vector spaces wouldn't match.)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert all 82 text chunks into 384-dimensional vectors.
# normalize_embeddings=True scales every vector to length 1.0 so inner product == cosine similarity.
embeddings = embed_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

# FAISS is written in C++ and strictly requires 32-bit floats (not NumPy's default 64-bit).
embeddings = np.array(embeddings, dtype="float32")

# Create a Flat Inner Product index sized to our vector dimension (384).
index = faiss.IndexFlatIP(embeddings.shape[1])

# Insert all 82 chunk vectors into the index (positions 0 through 81).
index.add(embeddings)
print(f"FAISS index ready with {index.ntotal} vectors.\n")

# ---------------------------------------------------------
# 3. Retrieval helper (returns top-k chunks with metadata)
# ---------------------------------------------------------
def retrieve_chunks(query: str, k: int = 3):
    # Encode the single query string into a (1, 384) vector using the same model & normalization.
    # Wrapping [query] in a list is required because .encode() expects a batch of strings.

    query_vec = embed_model.encode([query], normalize_embeddings=True)
    query_vec = np.array(query_vec, dtype="float32")

    # Search returns two 2D arrays of shape (1, k):
    # - scores[0]: similarity scores (higher = closer meaning, max 1.0)
    # - indices[0]: positions (0–81) of the best matching chunks in `chunks`

    scores, indices = index.search(query_vec, k)

    # Zip pairs each score with its matching index so we can rebuild clean result dicts.

    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "score": float(score),          # convert NumPy float32 to normal Python float
            "source": chunks[idx]["source"],
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
        })
    return results

# ---------------------------------------------------------
# 4. Context formatter + Grounded RAG Answerer
# ---------------------------------------------------------
def format_context(retrieved_chunks):
    # Turns the list of 3 chunk dicts into one readable, labeled text block for the LLM.
    # Labeling each chunk with Source & Page is what lets the LLM cite them accurately.

    blocks = []
    for i, c in enumerate(retrieved_chunks, start=1):
        blocks.append(
            f"[Chunk {i} | Source: {c['source']} | Page: {c['page']}]\n{c['text']}"
        )
    # Join all 3 labeled chunks separated by blank lines.
    return "\n\n".join(blocks)

# System instruction: the "rulebook" the LLM follows before reading the user's question.
# Without this, Gemini uses its own general DSA knowledge even if your PDF doesn't mention it.

SYSTEM_INSTRUCTION = """You are a grounded study-notes assistant.
Follow these rules:
1. Answer the user's question using ONLY the provided context chunks. You may synthesize bullet fragments and related facts that appear across the chunks.
2. Do NOT use outside knowledge or invent details not present in the context.
3. If the context does not contain information related to the question at all, respond strictly with:
   Not in the notes.
4. Otherwise, give a clear, concise answer and end with a Sources section formatted exactly like:
   Sources:
   - <filename> (Page <page_number>)"""

def answer_question(query: str, k: int = 3, score_threshold: float = 0.35):
    # Step A: Retrieve top-k chunks from FAISS
    top_chunks = retrieve_chunks(query, k=k)

    # Because FAISS returns results sorted highest-to-lowest, index 0 is the closest match.
    top_score = top_chunks[0]["score"]

    # Layer 1 Guardrail (Threshold Gate):
    # If even the single best chunk has cosine similarity < 0.35, the notes probably
    # don't cover this topic. Return early to save API calls and prevent hallucination.
    if top_score < score_threshold:
        return {
            "question": query,
            "top_score": round(top_score, 4),
            "answer": "Not in the notes.",
            "guardrail_triggered": True,
            "retrieved_sources": [f"{c['source']} (p.{c['page']})" for c in top_chunks],
        }

    # Step B: Build the user prompt by combining the labeled context + the actual question.
    context_text = format_context(top_chunks)
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"

    # Step C: Send the prompt to Gemini.
    # temperature=0.0 makes the model deterministic and factual (less creative/hallucinatory).
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
        ),
    )

    # Package everything neatly into a dictionary so Step 4's evaluation loop can inspect it.
    return {
        "question": query,
        "top_score": round(top_score, 4),
        "answer": response.text.strip(),
        "guardrail_triggered": False,
        "retrieved_sources": [f"{c['source']} (p.{c['page']})" for c in top_chunks],
    }

# ---------------------------------------------------------
# 5. Quick sanity test (1 in-scope + 1 out-of-scope query)
# ---------------------------------------------------------
# `if __name__ == "__main__":` means this demo block only runs when you execute
# `python qa_rag.py` directly—not if another script imports functions from this file.

if __name__ == "__main__":
    demo_questions = [
        "What is a linked list and how do nodes connect?",  # Should answer + cite PDF/page
        "What is the capital of France?",                   # Should trigger guardrail -> "Not in the notes."
    ]

    for q in demo_questions:
        print("=" * 70)
        print(f"Q: {q}")
        result = answer_question(q)
        print(f"Top Score: {result['top_score']} | Guardrail: {result['guardrail_triggered']}")
        print(f"\n{result['answer']}\n")