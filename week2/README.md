## Week 2: Search That Works

- **What I built:** A semantic retrieval and evaluation pipeline (`retrieval.py`) that loads the 82 DSA lecture chunks from `week1/chunks_output.json`, converts them into 384-dimensional dense vector embeddings using `sentence-transformers` (`all-MiniLM-L6-v2`), indexes them with FAISS (`IndexFlatIP`), and benchmarks meaning-based search against a TF-IDF keyword baseline across 15 DSA test questions using Hit@3.
- **How to run it:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  cd week2
  python retrieval.py
  ```
- **Results:**
  - Indexed 82 chunks into an `(82, 384)` `float32` FAISS index and an `(82, 1990)` TF-IDF matrix.
  - Evaluated 15 DSA test questions (exact-term and paraphrased queries) using Hit@3:

    | Method | Hits | Hit@3 Rate |
    | --- | --- | --- |
    | Embeddings (FAISS — `all-MiniLM-L6-v2`) | 15/15 | 100.0% |
    | Keyword Baseline (TF-IDF) | 14/15 | 93.3% |

    *(Note: Prior to fixing the missing hyphen in `"2- Algorithm.pdf"` inside `test_cases`, the raw run printed 14/15 (93.3%) for FAISS and 13/15 (86.7%) for TF-IDF.)*

- **What was hard and how I fixed it:** On Windows 11, Smart App Control blocked PyTorch's compiled C extension (`torch\_C.pyd`) from importing with an Application Control policy error. I resolved this by disabling Smart App Control so the local `.venv` could run `sentence-transformers` on CPU (~2 seconds to encode all 82 chunks). During evaluation, Question #2 also returned a false MISS for both engines due to a filename typo (`"2 Algorithm.pdf"` instead of `"2- Algorithm.pdf"`), which I caught by printing the unique `source` strings directly from `chunks_output.json`.

### Tools
Python 3.13, `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`, `scikit-learn`, `numpy`, `json`, `pathlib`, VS Code, Git/GitHub

### How It Works
1. **Loading & Aligning Chunk Data (`json.load`, `pathlib.Path`):** `Path("../week1/chunks_output.json")` locates Week 1's output one directory up. `json.load(f)` reads all 82 metadata dictionaries into `chunks`, and `[chunk["text"] for chunk in chunks]` extracts a flat `texts` list while preserving index order so `texts[i]` always maps back to `chunks[i]["source"]` and `chunks[i]["page"]`.
2. **Generating Dense Vector Embeddings (`SentenceTransformer`):** `SentenceTransformer("all-MiniLM-L6-v2")` encodes all 82 chunks via `model.encode(texts, normalize_embeddings=True, show_progress_bar=True)` into an `(82, 384)` matrix. Setting `normalize_embeddings=True` scales every vector to unit length (`1.0`), and `np.array(embeddings, dtype="float32")` converts it to the 32-bit float format required by FAISS.
3. **FAISS Indexing & Semantic Search (`faiss.IndexFlatIP`):** `faiss.IndexFlatIP(384)` creates a Flat Inner Product index and `index.add(embeddings)` stores all 82 vectors. Because vectors are unit-normalized, inner product (dot product) is mathematically identical to cosine similarity. Inside `search_embeddings(query, k=3)`, any user question is encoded with the same model and searched via `index.search(query_vec, k)` to return the Top 3 matching chunks with similarity scores and `source`/`page` metadata.
4. **TF-IDF Keyword Baseline (`TfidfVectorizer`):** `TfidfVectorizer(stop_words="english")` fits on `texts` via `fit_transform(texts)` to produce an `(82, 1990)` sparse matrix of rare-word weights. Inside `search_tfidf(query, k=3)`, queries are mapped into the exact same vocabulary using `.transform([query])`, scored with `cosine_similarity(query_vec, tfidf_matrix).flatten()`, and ranked using `np.argsort(scores)[::-1][:k]`.
5. **Hit@3 Evaluation Across 15 Test Questions:** Loops through 15 exact-term and paraphrased DSA queries in `test_cases`, pulls the Top 3 source PDFs from both `search_embeddings()` and `search_tfidf()`, and records a `HIT` if `expected_source` appears in the Top 3. On paraphrased queries without exact textbook keyword overlap—such as *"How do you cut the search space in half in a sorted array?"*—FAISS semantic search hits the divide-and-conquer chunk while TF-IDF misses.