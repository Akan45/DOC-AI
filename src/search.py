# src/search.py

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# -------- CLEAN TEXT (remove messy OCR lines) --------
def clean_text(text):
    # Remove extra whitespace & join lines properly
    lines = text.split("\n")
    cleaned = [line.strip() for line in lines if line.strip()]  # remove empty lines
    return " ".join(cleaned)  # merge into paragraphs


# -------- EXTRACT ONLY RELEVANT SENTENCES --------
def extract_relevant(text, query):
    query_lower = query.lower()
    sentences = text.split(".")  # split into sentences

    # collect sentences containing the query
    matches = [s.strip() for s in sentences if query_lower in s.lower()]

    # if found relevant text -> return it
    if matches:
        return ". ".join(matches)

    # else return first 300 chars as a fallback
    return text[:300]


# -------- LOAD CHUNK TEXT --------
def read_chunk(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# -------- SIMILARITY SCORE --------
def distance_to_similarity(dist):
    return 1 / (1 + dist)


# -------- SEARCH FUNCTION --------
def search(query, k=3):
    # load FAISS
    index = faiss.read_index("./data/faiss/faiss_index.index")

    # load chunk file paths
    with open("./data/embeddings/paths.txt", "r") as f:
        paths = [line.strip() for line in f.readlines()]

    # encode query
    model = SentenceTransformer(MODEL_NAME)
    q_vec = model.encode([query])

    # FAISS search
    distances, indices = index.search(q_vec, k)

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        path = paths[idx]
        original_text = read_chunk(path)

        # clean and extract relevant text
        cleaned = clean_text(original_text)
        relevant = extract_relevant(cleaned, query)

        results.append({
            "path": path,
            "text": relevant,
            "distance": float(dist),
            "similarity": distance_to_similarity(dist)
        })

    return results


# -------- TESTING MODE --------
if __name__ == "_main_":
    q = input("Enter your query: ")
    output = search(q, k=3)

    print("\n----- RESULTS -----")
    for r in output:
        print("FILE:", r["path"])
        print("SIMILARITY:", r["similarity"])
        print(r["text"])
        print("-" * 40)