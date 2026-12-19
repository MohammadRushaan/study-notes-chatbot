# pip install pdfplumber
# import pdfplumber

# pip install pymupdf
# import fitz

# pip install pypdf
from pypdf import PdfReader
import os

# We can use any of these 3 libraries

reader = PdfReader("AI Engineering O'Rielly.pdf")
# Read Pdf

numPage = len(reader.pages)

print(numPage) # print no. of pages

page = reader.pages[0] # Access first page
print(page.extract_text()) # extract text from page 1

# To extract text from multiple pages just use a loop

# for i in range(numPage):      #Extract the entire pdf text
#     page = reader.pages[i]
#     print(page.extract_text())

# To get images
for i in page.images:
  # Strip the original extension (.jp2) and replace it with .png
  name_without_ext = os.path.splitext(i.name)[0]
  i.image.save(f"{name_without_ext}.png")


# You can use pdf plumber for the tables

""" with pdfplumber.open('file.pdf') as f:
        for i in f.pages:
            print(i.extract_tables())
"""

# in Pymupdf 
""" doc = fitz.open('file.pdf') --- creates document object
    print(doc.page_count)
    print(doc.metadata)
    page = doc.load_page(0)
    print(page.get_text())

    pix = page.get_pixmap() -- make image of pdf page
    pix.save(f"page_{page.number}.png")

    links = page.get_links()
    print(links)

"""