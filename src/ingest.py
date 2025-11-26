# src/ingest.py
import os
from pathlib import Path
from src.utils import read_pdf, chunk_text_by_chars, save_chunks

SAMPLES_DIR = "./data/samples"
CHUNKS_DIR = "./data/chunks"

def ingest_folder(folder_path: str = SAMPLES_DIR, out_dir: str = CHUNKS_DIR,
                  chunk_size: int = 500, overlap: int = 50):
    """
    Read all PDFs from folder_path, extract text, chunk it, and save chunks.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pdf_files = list(Path(folder_path).glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found in", folder_path)
        return

    for pdf in pdf_files:
        print("Processing:", pdf.name)
        text = read_pdf(str(pdf))
        if not text.strip():
            print("  -> No text found in", pdf.name)
            continue
        chunks = chunk_text_by_chars(text, chunk_size=chunk_size, overlap=overlap)
        base_name = pdf.stem
        save_chunks(chunks, out_dir, base_name)

if __name__ == "__main__":
    # When run directly, ingest the samples folder
    ingest_folder()
