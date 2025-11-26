# src/app/streamlit_app.py

import streamlit as st
import faiss
from sentence_transformers import SentenceTransformer

# -------- MODEL NAME --------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# -------- LOAD FAISS INDEX --------
@st.cache_resource
def load_faiss():
    index = faiss.read_index("./data/faiss/faiss_index.index")
    with open("./data/embeddings/paths.txt", "r") as f:
        paths = [line.strip() for line in f.readlines()]
    return index, paths

# -------- LOAD MODEL --------
@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)

# -------- CLEAN TEXT --------
def clean_text(text):
    lines = text.split("\n")
    cleaned = [line.strip() for line in lines if line.strip()]
    return " ".join(cleaned)

# -------- EXTRACT RELEVANT SENTENCES --------
def extract_relevant(text, query):
    sentences = text.split(".")
    q = query.lower()
    matches = [s.strip() for s in sentences if q in s.lower()]
    if matches:
        return ". ".join(matches)
    return text[:300]

# -------- HIGHLIGHT QUERY --------
def highlight(text, query):
    return text.replace(query, f"**:green[{query}]**")

# -------- SEARCH FUNCTION --------
def search(query, k=3):
    index, paths = load_faiss()
    model = load_model()

    query_vec = model.encode([query])
    distances, indices = index.search(query_vec, k)

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        path = paths[idx]
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

        cleaned = clean_text(raw)
        snippet = extract_relevant(cleaned, query)

        results.append({
            "path": path,
            "text": snippet,
            "distance": float(dist),
            "similarity": 1 / (1 + dist)
        })
    return results

# -------- STREAMLIT UI --------
st.set_page_config(page_title="DocuFind AI", layout="wide")

st.title("📄 DocuFind AI – Intelligent Document Search")
st.write("Ask questions about your document. Uses Embeddings + FAISS for semantic search.")

query = st.text_input("🔍 Enter your question:")

k = st.slider("Number of results:", 1, 10, 3)

if st.button("Search"):
    if not query.strip():
        st.warning("Please enter a valid question.")
    else:
        results = search(query, k)
        st.subheader("🔎 Search Results:")

        for i, r in enumerate(results):
            highlighted = highlight(r["text"], query)

            st.markdown(f"""
            <div style="padding:15px; border-radius:12px; border:1px solid #ccc; background:#f8f9fa; margin-bottom:20px">
            <h4>Result {i+1}</h4>
            <b>File:</b> {r['path']}<br>
            <b>Similarity:</b> {r['similarity']:.4f}<br><br>
            {highlighted}
            </div>
            """, unsafe_allow_html=True)
