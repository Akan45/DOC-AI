# src/app/streamlit_app_plus.py
"""
DocuFind AI — Plus (LLM-enhanced) with polished UI:
- Dark mode toggle
- Collapsible retrieved chunks
- Sidebar quick-links
- Animated loading indicators
- Custom CSS theme
(keeps same processing / OCR / embedding / FAISS / LLM logic)
"""

import os
import io
import time
import hashlib
from pathlib import Path
from typing import List

import streamlit as st
import numpy as np
import faiss
from PIL import Image

import fitz  # PyMuPDF
import pytesseract
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import torch

# ----------------- CONFIG -----------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"
UPLOAD_DIR = Path("data/uploads")
CHUNKS_DIR = Path("data/app_chunks")
EMB_DIR = Path("data/app_embeddings")
FAISS_PATH = Path("data/app_faiss.index")
EMB_PATH = EMB_DIR / "embeddings.npy"
META_PATH = EMB_DIR / "meta.txt"

TESSERACT_CMD = os.environ.get("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if Path(TESSERACT_CMD).exists():
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

for d in [UPLOAD_DIR, CHUNKS_DIR, EMB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ----------------- UTILS / PROCESSING -----------------
def file_hash(path: Path) -> str:
    stt = path.stat()
    h = f"{path.name}-{stt.st_size}-{int(stt.st_mtime)}"
    return hashlib.md5(h.encode()).hexdigest()

def is_pdf_scanned(path: Path, sample_pages: int = 2) -> bool:
    try:
        doc = fitz.open(path)
        text_count = 0
        for i, page in enumerate(doc):
            if i >= sample_pages:
                break
            text_count += len(page.get_text().strip())
        doc.close()
        return text_count < 50
    except Exception:
        return True

def ocr_pdf_to_text(path: Path, dpi: int = 120) -> str:
    doc = fitz.open(path)
    out_lines = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img)
        out_lines.append(text)
    doc.close()
    return "\n".join(out_lines)

def text_pdf_to_text(path: Path) -> str:
    doc = fitz.open(path)
    out_lines = []
    for page in doc:
        out_lines.append(page.get_text())
    doc.close()
    return "\n".join(out_lines)

def clean_text(text: str) -> str:
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return " ".join(lines)

def chunk_text_streaming(text: str, chunk_size: int = 1500, overlap: int = 200, max_chunks: int = 200) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    L = len(text)
    i = 0
    while start < L and i < max_chunks:
        end = min(start + chunk_size, L)
        chunk = text[start:end]
        chunks.append(chunk)
        i += 1
        start = end - overlap
    return chunks

# ----------------- MODEL / CACHE -----------------
@st.cache_resource
def load_embed_model():
    return SentenceTransformer(MODEL_NAME)

@st.cache_resource
def load_llm_model():
    device = 0 if torch.cuda.is_available() else -1
    try:
        return pipeline("text2text-generation", model=LLM_MODEL, device=device)
    except Exception:
        return pipeline("text2text-generation", model=LLM_MODEL, device=-1)

# ----------------- EMBEDDING & FAISS -----------------
def build_embeddings_and_index(chunk_files: List[str], progress_callback=None):
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    model = load_embed_model()
    texts = []
    metas = []
    n = len(chunk_files)
    for i, p in enumerate(chunk_files):
        texts.append(Path(p).read_text(encoding="utf-8"))
        metas.append(str(p))
        if progress_callback:
            progress_callback(i + 1, n)
    embs = model.encode(texts, show_progress_bar=True)
    embs = np.array(embs).astype("float32")
    np.save(EMB_PATH, embs)
    with open(META_PATH, "w", encoding="utf-8") as f:
        for m in metas:
            f.write(m + "\n")
    dim = embs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embs)
    faiss.write_index(index, str(FAISS_PATH))
    return len(metas)

def load_faiss_and_meta():
    if not FAISS_PATH.exists() or not EMB_PATH.exists() or not META_PATH.exists():
        return None, None
    index = faiss.read_index(str(FAISS_PATH))
    with open(META_PATH, "r", encoding="utf-8") as f:
        metas = [l.strip() for l in f.readlines()]
    return index, metas

def query_index(query: str, k: int = 3):
    model = load_embed_model()
    index, metas = load_faiss_and_meta()
    if index is None:
        return []
    qv = model.encode([query]).astype("float32")
    D, I = index.search(qv, k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        meta = metas[idx]
        text = Path(meta).read_text(encoding="utf-8")
        cleaned = clean_text(text)
        results.append({
            "path": meta,
            "text": cleaned,
            "distance": float(dist),
            "similarity": 1.0 / (1.0 + float(dist))
        })
    return results

# ----------------- LLM ANSWER -----------------
def llm_generate_answer(question: str, retrieved_chunks: List[dict], max_context_chars: int = 2000):
    if not retrieved_chunks:
        return "No relevant information found in the indexed documents."
    context_parts = []
    total_len = 0
    for c in retrieved_chunks:
        txt = c.get("text", "")
        if not txt:
            continue
        if total_len + len(txt) > max_context_chars:
            break
        context_parts.append(txt)
        total_len += len(txt)
    context = "\n\n".join(context_parts)
    prompt = (
        "You are a helpful assistant. Use the context below to answer the question concisely. "
        "If the answer cannot be found in the context, reply 'The document does not contain this information.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    llm = load_llm_model()
    out = llm(prompt, max_length=200, num_return_sequences=1)
    text = out[0].get("generated_text") or out[0].get("text") or str(out[0])
    return text.strip()

# ----------------- UI: Theme / CSS / Helpers -----------------
st.set_page_config(page_title="DocuFind AI - Plus (LLM)", layout="wide")

# session state keys
if "section" not in st.session_state:
    st.session_state["section"] = "upload"  # 'upload' | 'build' | 'search'
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False

def toggle_dark_mode():
    st.session_state["dark_mode"] = not st.session_state["dark_mode"]

# Custom CSS: light and dark
LIGHT_CSS = """
:root{
  --bg: #ffffff;
  --card: #fafafa;
  --muted: #6b7280;
  --accent: #4A148C;
  --text: #0f172a;
  --border: #e6e6e6;
}
body { background: var(--bg); color: var(--text); }
.stApp { background: var(--bg); }
.card { background: var(--card); border-radius: 8px; padding: 16px; border: 1px solid var(--border); }
.header { color: var(--accent); font-weight:700; }
.snippet { background: linear-gradient(90deg, rgba(250,250,250,1), rgba(245,245,247,1)); padding:12px; border-radius:6px; }
.footer { color: var(--muted); font-size:13px; text-align:center; padding:8px; }
"""

DARK_CSS = """
:root{
  --bg: #0b1220;
  --card: #0f1724;
  --muted: #9ca3af;
  --accent: #7c3aed;
  --text: #e6eef8;
  --border: #121826;
}
body { background: var(--bg); color: var(--text); }
.stApp { background: var(--bg); color: var(--text); }
.card { background: var(--card); border-radius: 8px; padding: 16px; border: 1px solid var(--border); }
.header { color: var(--accent); font-weight:700; }
.snippet { background: rgba(255,255,255,0.02); padding:12px; border-radius:6px; }
.footer { color: var(--muted); font-size:13px; text-align:center; padding:8px; }
"""

def apply_css():
    css = DARK_CSS if st.session_state["dark_mode"] else LIGHT_CSS
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

apply_css()

# Top header block
st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center;">
  <div>
    <h1 class='header' style='margin:0'>📄 DocuFind AI — LLM Enhanced PDF Search</h1>
    <p style='margin:0; color:var(--muted)'>Upload documents → semantic search → LLM-powered concise answers with evidence</p>
  </div>
  <div style='text-align:right'>
    <small style='color:var(--muted)'>Built by <b>Akanksha Sahani</b></small>
  </div>
</div>
""", unsafe_allow_html=True)

# Sidebar: controls, links, dark mode toggle
st.sidebar.title("⚙️ Controls")
st.sidebar.markdown("**Quick links**")
if st.sidebar.button("⤴ Upload"):
    st.session_state["section"] = "upload"
    st.rerun()
if st.sidebar.button("🧭 Build index"):
    st.session_state["section"] = "build"
    st.rerun()
if st.sidebar.button("🔎 Search"):
    st.session_state["section"] = "search"
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.write("**Appearance**")
if st.sidebar.checkbox("Dark mode", value=st.session_state["dark_mode"], key="dark_toggle"):
    if not st.session_state["dark_mode"]:
        toggle_dark_mode()
        apply_css()
else:
    if st.session_state["dark_mode"]:
        toggle_dark_mode()
        apply_css()

st.sidebar.markdown("---")
st.sidebar.header("Index & chunk settings")
chunk_size = st.sidebar.number_input("Chunk size (chars)", value=1500, step=100, min_value=500, max_value=5000)
overlap = st.sidebar.number_input("Chunk overlap (chars)", value=200, step=50, min_value=0, max_value=1000)
max_chunks = st.sidebar.number_input("Max chunks per doc", value=50, step=10, min_value=1, max_value=500)
rebuild_now = st.sidebar.button("Rebuild index now")
tesseract_path_input = st.sidebar.text_input("Tesseract exe (optional)", value=str(TESSERACT_CMD))
if tesseract_path_input and Path(tesseract_path_input).exists():
    pytesseract.pytesseract.tesseract_cmd = tesseract_path_input

# Helper: animated dots for long ops (non-blocking)
def animated_dots(duration=2, prefix="Processing"):
    holder = st.empty()
    end = time.time() + duration
    i = 0
    while time.time() < end:
        dots = "." * (i % 4)
        holder.info(f"{prefix}{dots}")
        time.sleep(0.6)
        i += 1
    holder.empty()

# ----------------- SECTION: UPLOAD -----------------
if st.session_state["section"] == "upload":
    st.markdown("### 🔹  Upload PDF Document")
    uploaded = st.file_uploader("Upload PDF files (multi)", type=["pdf"], accept_multiple_files=True)

    if uploaded:
        st.success(f"{len(uploaded)} file(s) selected.")
        processed_files = []
        with st.spinner("Saving uploads..."):
            for u in uploaded:
                save_path = UPLOAD_DIR / u.name
                if save_path.exists():
                    save_path = UPLOAD_DIR / f"{save_path.stem}_{int(time.time())}{save_path.suffix}"
                save_path.write_bytes(u.getbuffer())
                processed_files.append(save_path)
        st.info("Files saved to data/uploads/")
        st.session_state["last_uploaded"] = [str(p) for p in processed_files]
        st.session_state["section"] = "build"
        st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)

# ----------------- SECTION: BUILD INDEX -----------------
if st.session_state["section"] == "build":
    st.markdown("### 🔹  Building chunks & embeddings")
    # if prior uploaded saved paths exist, use them
    processed = st.session_state.get("last_uploaded", [])
    if processed:
        st.info(f"Found {len(processed)} uploaded file(s) to process.")
    else:
        st.info("No uploaded files found. Use the Upload tab to add PDFs or drop files in the uploader.")
    # upload files list if present
    if processed:
        # compute chunks for each file, store into CHUNKS_DIR/<filehash>/
        all_chunk_files = []
        for p_str in processed:
            p = Path(p_str)
            st.write(f"Processing: {p.name}")
            fh = file_hash(p)
            subdir = CHUNKS_DIR / fh
            subdir.mkdir(parents=True, exist_ok=True)
            existing = list(subdir.glob("*.txt"))
            if existing and not rebuild_now:
                st.info(f"Chunks exist for {p.name}; skipping chunking.")
                all_chunk_files += [str(x) for x in existing]
                continue
            scanned = is_pdf_scanned(p)
            st.write("Scanned:", scanned)
            if scanned:
                st.info("Running OCR (this may take a while).")
                # animated small feedback
                animated_dots(duration=2, prefix="Starting OCR")
                raw = ocr_pdf_to_text(p)
            else:
                raw = text_pdf_to_text(p)
            cleaned = clean_text(raw)
            chunks = chunk_text_streaming(cleaned, chunk_size=chunk_size, overlap=overlap, max_chunks=max_chunks)
            st.write(f"Created {len(chunks)} chunks.")
            for i, ch in enumerate(chunks):
                fname = subdir / f"{p.stem}_chunk{i}.txt"
                fname.write_text(ch, encoding="utf-8")
                all_chunk_files.append(str(fname))
        if not all_chunk_files:
            st.warning("No chunks were created. Check files or settings.")
        else:
            st.success("All uploaded PDFs processed into chunks.")
            # build embeddings & index with progress
            st.markdown("#### Building embeddings & FAISS index")
            prog = st.progress(0)
            status = st.empty()
            def prog_cb(i, n):
                pct = int(100 * (i / max(1, n)))
                prog.progress(pct)
                status.text(f"Embedding {i}/{n}")
            with st.spinner("Computing embeddings... (this may take a while)"):
                nvec = build_embeddings_and_index(all_chunk_files, progress_callback=prog_cb)
            prog.empty()
            status.empty()
            st.success(f"Index built with {nvec} vectors.")
    st.markdown("<hr>", unsafe_allow_html=True)

# allow rebuild from sidebar button (works regardless of current section)
if rebuild_now:
    # gather all chunks in subdirectories
    all_chunks = []
    for sub in CHUNKS_DIR.iterdir():
        if sub.is_dir():
            all_chunks += [str(p) for p in sub.glob("*.txt")]
    if all_chunks:
        with st.spinner("Rebuilding embeddings & index..."):
            animated_dots(duration=2, prefix="Starting rebuild")
            build_embeddings_and_index(all_chunks)
        st.success("Rebuilt index.")
    else:
        st.warning("No existing chunk files found to rebuild.")

# ----------------- SECTION: SEARCH -----------------
if st.session_state["section"] == "search" or "section" in st.session_state:
    # show the search UI (the search section is always visible under build/upload)
    st.markdown("### 🔹  Searching the Indexed Document")
    query = st.text_input("Enter your question (example: 'email id'):")
    k = st.slider("Top-k results", 1, 10, 3)
    if st.button("Search"):
        if not query.strip():
            st.warning("Please enter a question")
        else:
            # animated feedback while searching & LLM
            with st.spinner("Searching index..."):
                animated_dots(duration=1.5, prefix="Searching")
                retrieved = query_index(query, k)
            if not retrieved:
                st.info("No index available. Upload PDFs and build index first.")
            else:
                # LLM generation with animated progress
                with st.spinner("Generating final answer (LLM)..."):
                    animated_dots(duration=2.4, prefix="Generating answer")
                    answer = llm_generate_answer(query, retrieved)
                # final answer block
                st.markdown("## 🧠 Final Answer (LLM)")
                st.markdown(f"<div class='card'><div class='snippet'>{answer}</div></div>", unsafe_allow_html=True)
                st.markdown("---")
                st.markdown("## 📄 Supporting Evidence (Retrieved Chunks)")
                for i, r in enumerate(retrieved):
                    with st.expander(f"Result {i+1} — similarity {r['similarity']:.4f}", expanded=(i==0)):
                        st.markdown(f"**File:** `{r['path']}`")
                        st.write(r['text'])
                        # small action buttons
                        col1, col2 = st.columns([1,4])
                        with col1:
                            if st.button(f"Copy snippet {i+1}", key=f"copy_{i}"):
                                try:
                                    st.experimental_set_query_params()  # placeholder; copying to clipboard isn't directly supported
                                    st.success("Copied (placeholder).")
                                except Exception:
                                    st.warning("Copy not available in this runtime.")
                        with col2:
                            st.write("")  # reserved for future per-chunk controls
                st.markdown("<hr>", unsafe_allow_html=True)

# Footer
st.markdown("""
<hr style="border:1px solid var(--border);">
<div class='footer'>
    <b>DocuFind AI</b> — built by <b>Akanksha Sahani</b> &nbsp;|&nbsp;
    Intelligent PDF Search using Embeddings + LLM — Demo
</div>
""", unsafe_allow_html=True)
