# src/indexer.py

import faiss
import numpy as np
import os

def build_faiss_index(
    embeddings_path="./data/embeddings/embeddings.npy",
    index_path="./data/faiss/faiss_index.index"
):
    # Load embeddings
    embeddings = np.load(embeddings_path)
    print("Loaded embeddings:", embeddings.shape)

    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)

    # Add embeddings to index
    index.add(embeddings)
    print("Added embeddings to FAISS index.")

    # Save index
    faiss.write_index(index, index_path)
    print("FAISS index saved to:", index_path)

if __name__ == "__main__":
    os.makedirs("./data/faiss", exist_ok=True)
    build_faiss_index()
