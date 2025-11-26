# src/chunker.py

import os
from pathlib import Path

def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

def chunk_ocr_file(
    ocr_path="./data/chunks/tcs_ocr_text.txt",
    out_dir="./data/chunks/"
):
    text = Path(ocr_path).read_text(encoding="utf-8")
    chunks = chunk_text(text)

    # Delete old chunks
    for old in Path(out_dir).glob("tcs_chunk_*.txt"):
        old.unlink()

    # Save new chunks
    for i, chunk in enumerate(chunks):
        chunk_file = Path(out_dir) / f"tcs_chunk_{i}.txt"
        chunk_file.write_text(chunk, encoding="utf-8")

    print(f"Created {len(chunks)} chunks!")

if __name__ == "_main_":
    chunk_ocr_file()