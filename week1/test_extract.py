import re
#: Python’s built-in Regular Expressions library, used for pattern-based find-and-replace on messy text.

from pypdf import PdfReader
# class from pypdf that parses a PDF file into a list of accessible page objects.


def clean_text(raw_text: str) -> str:
    """Strip PowerPoint bullet glyphs, standalone slide numbers, and extra spaces."""
    # Remove PowerPoint Wingdings/symbol glyphs and standard bullet characters
    text = re.sub(r"[\uf000-\uf0ff•▪▸►◆]", " ", raw_text)

    cleaned_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        # Skip empty lines or lines that are just a slide number (e.g., "3" or "12")
        if not stripped or stripped.isdigit():
            continue
        cleaned_lines.append(stripped)

    joined = " ".join(cleaned_lines)
    # Stitches all surviving lines back into one continuous paragraph separated by spaces.
    return re.sub(r"\s+", " ", joined).strip()
    # matches one or more consecutive whitespace characters 
    # (double spaces, tabs, leftover newlines) and collapses them into a single " "


reader = PdfReader("sample_notes/1- Introduction DSA.pdf")

chunk_list = [] #The master list that will hold every finished dictionary
current_words = [] #A rolling buffer (list of individual word strings) that 
                    # accumulates words across consecutive slides until we 
                    # have enough for a full 350-word chunk
start_page = 1

for page_num, page in enumerate(reader.pages, start=1):
    cleaned = clean_text(page.extract_text() or "")
    words = cleaned.split()
    if not words:
        continue

    # If starting a fresh buffer, record which slide this chunk begins on
    if not current_words:
        start_page = page_num

    current_words.extend(words)

    # Once we reach ~350 words, save a chunk and keep the last 50 words as overlap
    while len(current_words) >= 350:
        chunk_text = " ".join(current_words[:350])
        chunk_list.append(
            {
                "source": "1- Introduction DSA.pdf",
                "page": start_page,
                "word_count": 350,
                "text": chunk_text,
            }
        )
        # Carry over the last 50 words for context continuity
        current_words = current_words[300:]
        start_page = page_num

# Save any remaining words at the end of the PDF so nothing gets dropped
if current_words:
    chunk_list.append(
        {
            "source": "1- Introduction DSA.pdf",
            "page": start_page,
            "word_count": len(current_words),
            "text": " ".join(current_words),
        }
    )

print(f"Total chunks created: {len(chunk_list)}")
print("First chunk preview:\n", chunk_list[0])