"""  Step 1: Bring the week1s chunks to this week """

import json
from pathlib import Path

# 1. Build the path to Week 1's output file.
# Since this script runs inside week2/, ".." goes up one folder to the repo root,
# then into week1/chunks_output.json.
chunks_path = Path("../week1/chunks_output.json")

# 2. Open and parse the JSON file into a Python list of dictionaries.
# encoding="utf-8" ensures special symbols or quotes load cleanly on Windows.
with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# 3. Extract just the "text" field from each chunk dictionary into a flat list.
# Both sentence-transformers and TF-IDF expect a list of strings, not dictionaries.
# Keeping the exact same order guarantees texts[i] always belongs to chunks[i].
texts = [chunk["text"] for chunk in chunks]

# 4. verify the count and inspect the first chunk.
print(f"Total chunks loaded: {len(chunks)}")
print(f"Total texts extracted: {len(texts)}")
print(f"First chunk source: {chunks[0]['source']} | Page: {chunks[0]['page']}")
print(f"First chunk preview: {texts[0][:120]}...")

""" Step 2 : Load the transformer for embedding and pass the chunk text"""

import numpy as np
from sentence_transformers import SentenceTransformer

# 5. Load the lightweight pretrained embedding model.
# The first run downloads ~80-90 MB and caches it locally on your machine.
# Subsequent runs load directly from cache in a couple of seconds.
print("\nLoading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# 6. Encode all 82 chunk texts into dense vectors (384 numbers per chunk).
# - normalize_embeddings=True scales every vector to length 1.0 so dot product
#   equals cosine similarity in Step 4.
# - show_progress_bar=True lets you watch the encoding progress on CPU.
print("Encoding chunks into embeddings...")
embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=True,
)

# 7. Convert the NumPy array to float32 because FAISS strictly requires 32-bit floats.
embeddings = np.array(embeddings, dtype="float32")

# 8. verify the matrix shape, data type, and sample values.
print(f"Embeddings shape: {embeddings.shape}")   # Expected: (82, 384)
print(f"Embeddings dtype: {embeddings.dtype}")   # Expected: float32
print(f"First 5 values of chunk 0 vector: {embeddings[0][:5]}")

""" Step 3: Given a question, return the Top 3 closest chunks. Building the FAISS Index & Semantic Search Function"""

import faiss

# 9. Get the vector dimension from our embeddings matrix (384 for all-MiniLM-L6-v2).
dimension = embeddings.shape[1]

# 10. Create a FAISS Flat Inner Product (dot product) index.
# Because our vectors were normalized to length 1.0 in Step 3,
# Inner Product (IP) is mathematically identical to Cosine Similarity.
index = faiss.IndexFlatIP(dimension)

# 11. Add all 82 chunk vectors into the FAISS index.
# FAISS keeps them in the exact same order as `chunks` and `texts` (0 to 81).
index.add(embeddings)
print(f"\nFAISS index built with {index.ntotal} vectors.")

# 12. Define a reusable function to search the FAISS index with any question.
def search_embeddings(query, k=3):
    # Encode the single query string into a (1, 384) float32 vector.
    # It must use the exact same model and normalization as the stored chunks.
    query_vec = model.encode([query], normalize_embeddings=True)
    query_vec = np.array(query_vec, dtype="float32")

    # Search returns two 2D arrays of shape (1, k):
    # - scores[0]: similarity scores (higher = closer meaning, max 1.0)
    # - indices[0]: positions of the matching chunks in `chunks`
    scores, indices = index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "score": float(score),
            "index": int(idx),
            "source": chunks[idx]["source"],
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
        })
    return results

# test with one paraphrased DSA question.
test_query = "How do you cut the search space in half in a sorted array?"
print(f"\nTest Query: '{test_query}'")
print("--- Top 3 Semantic (FAISS) Results ---")

for rank, res in enumerate(search_embeddings(test_query, k=3), start=1):
    print(f"{rank}. [Score: {res['score']:.4f}] {res['source']} (Page {res['page']})")
    print(f"   Preview: {res['text'][:120]}...\n")

""" Step 5: Building the TF-IDF Keyword Baseline""" 

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 14. Build the TF-IDF vectorizer and fit it on all 82 chunk texts.
# - stop_words="english" ignores common filler words ("the", "is", "in", etc.).
# - fit_transform learns the vocabulary from your DSA notes AND converts every
#   chunk into a sparse TF-IDF vector in one step.
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(texts)
print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")  # (82, number_of_unique_words)

# 15. Define a reusable function to search using TF-IDF keyword overlap.
def search_tfidf(query, k=3):
    # Convert the query into a TF-IDF vector using the SAME vocabulary.
    # Always use .transform() here (never .fit_transform()) so columns stay aligned.
    query_vec = vectorizer.transform([query])

    # Compute cosine similarity between the query vector and all 82 chunk vectors.
    # .flatten() turns the (1, 82) result into a simple 1D array of 82 scores.
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # Sort indices from highest score to lowest and take the top k.
    # argsort() sorts ascending, [::-1] reverses it to descending, [:k] slices top k.
    top_indices = np.argsort(scores)[::-1][:k]

    results = []
    for idx in top_indices:
        results.append({
            "score": float(scores[idx]),
            "index": int(idx),
            "source": chunks[idx]["source"],
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
        })
    return results

# 16. Side-by-side comparison on the exact same test query from Step 4.
print(f"\n--- Top 3 Keyword (TF-IDF) Results for: '{test_query}' ---")
for rank, res in enumerate(search_tfidf(test_query, k=3), start=1):
    print(f"{rank}. [Score: {res['score']:.4f}] {res['source']} (Page {res['page']})")
    print(f"   Preview: {res['text'][:120]}...\n")

""" Step 6: Evaluating TFIDF and FAISS on 15 Test Questions & Building the Comparison Table"""

# 17. Define 15 test questions grounded in your DSA lecture PDFs.
# Mix exact-term queries and paraphrased queries so the comparison is fair.
# IMPORTANT: Check that each "expected_source" matches the exact filename
# printed in your chunks_output.json (for example, "2 Algorithm.pdf" vs "2- Algorithm.pdf").
test_cases = [
    {"question": "What is the main objective of studying data structures?", "expected_source": "1- Introduction DSA.pdf"},
    {"question": "How is an algorithm defined in terms of well-defined instructions?", "expected_source": "2- Algorithm.pdf"},
    {"question": "What is Big-O notation used for when analyzing running time?", "expected_source": "3- Algorithmic Complexity.pdf"},
    {"question": "How do you measure the time and space efficiency of a program?", "expected_source": "3- Algorithmic Complexity.pdf"},
    {"question": "How are elements stored in contiguous memory locations?", "expected_source": "4-Arrays.pdf"},
    {"question": "What is a linked list and how do nodes connect to each other?", "expected_source": "5- Linked Lists.pdf"},
    {"question": "Why can you only move sequentially one node at a time in a linked list?", "expected_source": "5- Linked Lists.pdf"},
    {"question": "How does a stack follow the LIFO principle with push and pop?", "expected_source": "6- Stacks.pdf"},
    {"question": "How does quick sort partition around a pivot element?", "expected_source": "6- Stacks.pdf"},
    {"question": "How does a queue work with FIFO insertion and deletion?", "expected_source": "6- Queue.pdf"},
    {"question": "What is a hash function and how are collisions resolved?", "expected_source": "7- Hashing.pdf"},
    {"question": "What is a threaded binary tree and what does an inorder predecessor point to?", "expected_source": "8- Tree.pdf"},
    {"question": "How are vertices and edges represented in a graph?", "expected_source": "9- Graph.pdf"},
    {"question": "What is the average-case complexity of comparison-based sorting?", "expected_source": "10- Sorting Algorithms.pdf"},
    {"question": "How do you cut the search space in half in a sorted array?", "expected_source": "6- Stacks.pdf"},
]

# 18. Evaluate for both Semantic Search (FAISS) and Keyword Search (TF-IDF).
# A "Hit@3" counts as 1 if the expected PDF appears anywhere in the top 3 results.
emb_hits = 0
tfidf_hits = 0

print("\n" + "=" * 95)
print(f"{'#':<3} {'Question':<52} {'Expected PDF':<20} {'FAISS':<7} {'TF-IDF':<7}")
print("=" * 95)

for i, case in enumerate(test_cases, start=1):
    q = case["question"]
    expected = case["expected_source"]

    # Fetch top 3 chunk sources from each search engine
    emb_sources = [r["source"] for r in search_embeddings(q, k=3)]
    tfidf_sources = [r["source"] for r in search_tfidf(q, k=3)]

    # Check whether the expected PDF is in the top 3 results
    emb_ok = expected in emb_sources
    tfidf_ok = expected in tfidf_sources

    emb_hits += int(emb_ok)
    tfidf_hits += int(tfidf_ok)

    # Truncate long question text just to keep the terminal table aligned
    q_short = q[:49] + "..." if len(q) > 52 else q
    exp_short = expected[:17] + "..." if len(expected) > 20 else expected
    print(f"{i:<3} {q_short:<52} {exp_short:<20} {'HIT' if emb_ok else 'MISS':<7} {'HIT' if tfidf_ok else 'MISS':<7}")

# 19. Compute and print the final Hit@3 percentage table.
total = len(test_cases)
emb_rate = (emb_hits / total) * 100
tfidf_rate = (tfidf_hits / total) * 100

print("=" * 95)
print(f"\nFinal Hit@3 Summary ({total} Test Questions)")
print("-" * 45)
print(f"{'Method':<25} {'Hits':<10} {'Hit@3 Rate':<10}")
print("-" * 45)
print(f"{'Embeddings (FAISS)':<25} {emb_hits}/{total:<8} {emb_rate:.1f}%")
print(f"{'Keyword (TF-IDF)':<25} {tfidf_hits}/{total:<8} {tfidf_rate:.1f}%")
print("-" * 45)