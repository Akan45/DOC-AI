import os
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_chunks(chunk_folder="./data/chunks/"):
    chunks = []
    filenames = []
    for file in Path(chunk_folder).glob("*.txt"):
        text = file.read_text(encoding="utf-8")
        chunks.append(text)
        filenames.append(str(file))
    return chunks, filenames

def generate_embeddings(text_list):
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(text_list, show_progress_bar=True)
    return embeddings

def save_embeddings(embeddings, paths, out_folder="./data/embeddings/"):
    os.makedirs(out_folder, exist_ok=True)
    np.save(os.path.join(out_folder, "embeddings.npy"), embeddings)
    with open(os.path.join(out_folder, "paths.txt"), "w") as f:
        for p in paths:
            f.write(p + "\n")
    print("Embeddings saved successfully!")

# ★ ADD THIS SECTION ★
if __name__ == "_main_":
    print("Loading chunks...")
    chunks, paths = load_chunks()

    print(f"Found {len(chunks)} chunks")

    print("Generating embeddings...")
    embeddings = generate_embeddings(chunks)

    print("Saving embeddings...")
    save_embeddings(embeddings, paths)

    print("Done!")