# 📄 DocuFind AI — Intelligent Document Search (LLM + RAG + OCR)

DocuFind AI is a fully offline Retrieval-Augmented Generation (RAG) system that can:

🧠 Understand your PDF documents

🔍 Perform semantic search

🤖 Generate final answers using a local LLM

📄 Extract text from scanned PDFs using OCR

⚡ Work completely offline (No API keys!)

🖥️ Provide a clean Streamlit web interface

This project combines OCR + Embeddings + FAISS Vector Search + Local LLM (Flan-T5) into one powerful, end-to-end application.

## 🚀 Features
### ✔ 1. Multi-PDF Upload

Upload one or many PDFs.
The system automatically stores and processes them.

### ✔ 2. Smart Text Extraction

If PDF has text → extract directly

If PDF is scanned → automatically runs OCR (PyMuPDF + Tesseract)

### ✔ 3. Text Cleaning + Chunking

Long documents are converted into clean, structured text blocks with:

Adjustable chunk size

Adjustable overlap

Max chunk limits for safety

### ✔ 4. Embeddings with Sentence Transformers

Uses MiniLM-L6-v2 to convert chunks into vector embeddings.

### ✔ 5. FAISS Vector Index

All embeddings are stored in a FAISS index for fast semantic search.

### ✔ 6. Local LLM Answering

Uses Flan-T5 (Base or Small) to generate:

Clean

Concise

Context-aware answers

No cloud required — runs fully locally.

### ✔ 7. Beautiful Streamlit UI

Upload PDFs

Build index

Ask questions

See both LLM answer and source evidence

## 🧠 Architecture (RAG Pipeline)
                ┌─────────────────────┐
                │   PDF Upload (UI)   │
                └─────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │   Text Extraction     │
              │  (PyMuPDF / OCR)      │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │   Cleaning & Chunks   │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │    Embeddings (ML6)   │
              └───────────┬───────────┘
                          │
            ┌─────────────▼──────────────┐
            │   Vector Index (FAISS)      │
            └─────────────┬──────────────┘
                          │
                Query ────┘
                          │
            ┌─────────────▼──────────────┐
            │  Top-K Retrieved Chunks    │
            └─────────────┬──────────────┘
                          │
            ┌─────────────▼──────────────┐
            │   Local LLM (Flan-T5)      │
            │   Final Answer Generation   │
            └─────────────┬──────────────┘
                          │
                ┌─────────▼─────────┐
                │   Streamlit UI    │
                └────────────────────┘

## 🛠️ Installation
1️⃣ Clone the repository
```
git clone <your repo link>
cd DocuFind-AI 
```

2️⃣ Create and activate virtual environment
```
python -m venv venv
source venv/bin/activate     # Mac/Linux
venv\Scripts\activate        # Windows
```

3️⃣ Install Python dependencies
```
pip install -r requirements.txt
```


(or use the manual list below)
```
streamlit
sentence-transformers
faiss-cpu
pymupdf
pytesseract
Pillow
transformers
accelerate
sentencepiece
numpy
```

4️⃣ Install Tesseract OCR (Windows)

Download installer (UB Mannheim recommended):
https://github.com/UB-Mannheim/tesseract/wiki

Set environment variable (or use UI input):
```
setx TESSERACT_CMD "C:\Program Files\Tesseract-OCR\tesseract.exe"
```
▶️ Running the App
```
streamlit run src/app/streamlit_app_plus.py
```


The app will open automatically at:

http://localhost:8501

## 💡 How It Works 

Upload PDF(s)

App extracts text → OCR if needed

Text cleaned & chunked

Embeddings generated

FAISS index built

Enter query → nearest chunks retrieved

Local LLM generates final answer

UI displays final answer + supporting evidence