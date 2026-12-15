# Study-Notes Chatbot

A Retrieval-Augmented Generation (RAG) assistant that indexes Data Structures and Algorithms (DSA) lecture slides and answers study questions with exact source and page citations.

## Week 1: Prepare the Notes

- **What I built:** A Python ingestion and chunking pipeline (`prepare_notes.py`) that reads 10 converted DSA lecture slide PDFs from `sample_notes/`, strips PowerPoint symbol glyphs, isolated slide numbers, and export date footers, and merges short slides into overlapping 350-word chunks saved in `chunks_output.json` with `source`, `page`, and `word_count` metadata.
- **How to run it:**
  ```powershell

  .\.venv\Scripts\Activate.ps1
  cd week1
  python prepare_notes.py

  ```
- **Results:** Processed 10 DSA lecture PDFs into 82 clean chunks (350 words per full chunk with a 50-word sliding-window overlap) saved to week1/chunks_output.json

- **What was hard and how I fixed it:** Individual PowerPoint slides exported to PDF only contained ~40–80 words each and included Wingdings bullet icons (\uf0d8) and date footers (8/8/2026). I solved this by building a custom clean_text() regex filter and accumulating consecutive slides within each PDF into a rolling word buffer (current_words[300:] carryover) so chunks hit ~350 words without splitting definitions across slide boundaries, while still tracking the starting slide number and preserving leftover tail words at the end of each deck.

## Tools:
Python 3.13, pypdf, re, json, pathlib, VS Code, Git/GitHub

---

## How It Works

1. **Discovering the PDF Files (`pathlib.Path`):**
   `sorted(Path("sample_notes").glob("*.pdf"))` scans the `sample_notes/` directory and collects all 10 DSA lecture PDFs. Before processing each PDF, the script resets `current_words = []` and `start_page = 1` so content from one lecture deck never bleeds into the next.

2. **Page-by-Page Slide Extraction (`pypdf.PdfReader`):**
   `enumerate(reader.pages, start=1)` iterates through every slide in the active PDF with 1-based page indexing (`page_num = 1, 2, ...`). On each slide, `page.extract_text() or ""` pulls the raw text string (safely falling back to an empty string on image-only slides) and passes it into `clean_text()`.

3. **Regex & Line-Level Cleaning (`clean_text`):**
   - **Symbol removal:** `re.sub(r"[\uf000-\uf0ff•▪▸►◆]", " ", raw_text)` strips PowerPoint Wingdings bullet glyphs and icon characters that otherwise pollute word tokens.
   - **Line filtering:** Splits the slide on newlines (`text.splitlines()`) and skips empty lines, isolated slide numbers (`stripped.isdigit()`), and export date footers (`re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", stripped)`).
   - **Whitespace normalization:** Joins surviving lines and collapses multiple spaces or line breaks into single spaces (`re.sub(r"\s+", " ", joined).strip()`).

4. **Cross-Slide Buffer & Sliding-Window Chunking:**
   Because individual lecture slides average only ~40–80 words, each slide's cleaned words (`cleaned.split()`) are appended to a rolling list (`current_words.extend(words)`). Whenever `current_words` is empty, `start_page = page_num` locks in the starting slide of that chunk. Once `len(current_words) >= 350`, a `while` loop executes:
   - Joins the first 350 words (`" ".join(current_words[:350])`) and appends a metadata dictionary (`source`, `page`, `word_count`, `text`) to `chunk_list`.
   - Slices the buffer via `current_words = current_words[300:]`, dropping the first 300 words while retaining the last **50 words** as overlap for the next chunk, and updates `start_page = page_num`.

5. **End-of-File Tail Capture & JSON Serialization (`json.dump`):**
   After the final slide of a PDF is processed, `if current_words:` flushes any remaining words (< 350) into a final chunk so end-of-deck concepts are preserved. Once all 10 PDFs finish, `json.dump(chunk_list, f, indent=2, ensure_ascii=False)` writes all **82 structured chunks** to `chunks_output.json`.