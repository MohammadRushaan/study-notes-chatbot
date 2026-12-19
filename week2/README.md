# Study-Notes Chatbot

A Retrieval-Augmented Generation (RAG) assistant that indexes Data Structures and Algorithms (DSA) lecture slides and answers study questions with exact source and page citations.

---

## Week 1: Prepare the Notes

- **What I built:** A Python ingestion and chunking pipeline (`prepare_notes.py`) that reads 10 converted DSA lecture slide PDFs from `sample_notes/`, strips PowerPoint symbol glyphs, isolated slide numbers, and export date footers, and merges short slides into overlapping 350-word chunks saved in `chunks_output.json` with `source`, `page`, and `word_count` metadata.
- **How to run it:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  cd week1
  python prepare_notes.py
  ```
- **Results:** Processed 10 DSA lecture PDFs into 82 clean chunks (350 words per full chunk with a 50-word sliding-window overlap) saved to `week1/chunks_output.json`.
- **What was hard and how I fixed it:** Individual PowerPoint slides exported to PDF only contained ~40–80 words each and included Wingdings bullet icons (`\uf0d8`) and date footers (`8/8/2026`). I solved this by building a custom `clean_text()` regex filter and accumulating consecutive slides within each PDF into a rolling word buffer (`current_words[300:]` carryover) so chunks hit ~350 words without splitting definitions across slide boundaries, while still tracking the starting slide number and preserving leftover tail words at the end of each deck.

### Tools
Python 3.13, `pypdf`, `re`, `json`, `pathlib`, VS Code, Git/GitHub

### How It Works
1. **Discovering the PDF Files (`pathlib.Path`):** `sorted(Path("sample_notes").glob("*.pdf"))` scans the `sample_notes/` directory and collects all 10 DSA lecture PDFs. Before processing each PDF, the script resets `current_words = []` and `start_page = 1` so content from one lecture deck never bleeds into the next.
2. **Page-by-Page Slide Extraction (`pypdf.PdfReader`):** `enumerate(reader.pages, start=1)` iterates through every slide in the active PDF with 1-based page indexing (`page_num = 1, 2, ...`). On each slide, `page.extract_text() or ""` pulls the raw text string (safely falling back to an empty string on image-only slides) and passes it into `clean_text()`.
3. **Regex & Line-Level Cleaning (`clean_text`):**
   - **Symbol removal:** `re.sub(r"[\uf000-\uf0ff•▪▸►◆]", " ", raw_text)` strips PowerPoint Wingdings bullet glyphs and icon characters that otherwise pollute word tokens.
   - **Line filtering:** Splits the slide on newlines (`text.splitlines()`) and skips empty lines, isolated slide numbers (`stripped.isdigit()`), and export date footers (`re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", stripped)`).
   - **Whitespace normalization:** Joins surviving lines and collapses multiple spaces or line breaks into single spaces (`re.sub(r"\s+", " ", joined).strip()`).
4. **Cross-Slide Buffer & Sliding-Window Chunking:** Because individual lecture slides average only ~40–80 words, each slide's cleaned words (`cleaned.split()`) are appended to a rolling list (`current_words.extend(words)`). Whenever `current_words` is empty, `start_page = page_num` locks in the starting slide of that chunk. Once `len(current_words) >= 350`, a `while` loop executes:
   - Joins the first 350 words (`" ".join(current_words[:350])`) and appends a metadata dictionary (`source`, `page`, `word_count`, `text`) to `chunk_list`.
   - Slices the buffer via `current_words = current_words[300:]`, dropping the first 300 words while retaining the last 50 words as overlap for the next chunk, and updates `start_page = page_num`.
5. **End-of-File Tail Capture & JSON Serialization (`json.dump`):** After the final slide of a PDF is processed, `if current_words:` flushes any remaining words (< 350) into a final chunk so end-of-deck concepts are preserved. Once all 10 PDFs finish, `json.dump(chunk_list, f, indent=2, ensure_ascii=False)` writes all 82 structured chunks to `chunks_output.json`.

---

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