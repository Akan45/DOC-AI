from typing import List
from pypdf import PdfReader
import os
from pdf2image import convert_from_path
import pytesseract

# IMPORTANT: Add your tesseract installation path here
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def read_pdf(path: str) -> str:
    """
    Extract text from PDF.
    Try normal extract first. If not enough, use OCR page-by-page.
    """
    # 1) Try normal text extraction
    try:
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        if len(text.strip()) > 20:
            return text
    except:
        pass

    # 2) FALLBACK: OCR page-by-page
    print("Using OCR page-by-page for:", path)
    images = convert_from_path(path)

    full_text = ""  # DO NOT LET THIS GROW TOO BIG

    for idx, img in enumerate(images):
        print(f"OCR page {idx+1}/{len(images)}")
        page_text = pytesseract.image_to_string(img)

        # Clean the text slightly
        page_text = "\n".join([line.strip() for line in page_text.splitlines() if line.strip()])

        full_text += page_text + "\n"

    return full_text



def chunk_text_by_chars(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """ Split text into overlapping chunks. """
    if not text:
        return []
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def save_chunks(chunks: List[str], out_dir: str, base_name: str):
    os.makedirs(out_dir, exist_ok=True)
    for i, chunk in enumerate(chunks):
        filename = f"{base_name}chunk{i}.txt"
        with open(os.path.join(out_dir, filename), "w", encoding="utf-8") as f:
            f.write(chunk)