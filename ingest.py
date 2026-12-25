import os
import ollama
from pymongo import MongoClient
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "rag_db"
COLLECTION_NAME = "documents"
DOCS_DIR = "docs"


def read_file(filepath: str) -> str:
    if filepath.endswith(".pdf"):
        reader = PdfReader(filepath)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    text = " ".join(text.split())  # normalize whitespace/newlines
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def ingest_folder(folder: str):
    if not os.path.isdir(folder):
        print(f"Folder '{folder}' not found. Create it and add .txt, .md, or .pdf files.")
        return

    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    col = client[DB_NAME][COLLECTION_NAME]

    supported = (".txt", ".md", ".pdf")
    files = [f for f in os.listdir(folder) if f.lower().endswith(supported)]

    if not files:
        print(f"No supported files ({', '.join(supported)}) found in '{folder}'.")
        return

    for filename in files:
        filepath = os.path.join(folder, filename)
        print(f"\nProcessing {filename}...")

        raw_text = read_file(filepath)
        chunks = chunk_text(raw_text, chunk_size=500, overlap=100)

        if not chunks:
            print(f"  [skip] No readable text found in {filename}.")
            continue

        # Replace previous chunks for this file so re-running avoids duplicates
        col.delete_many({"source": filename})

        docs = []
        for i, chunk in enumerate(chunks):
            res = ollama.embed(model=EMBED_MODEL, input=chunk)
            docs.append({
                "source": filename,
                "chunk_index": i,
                "text": chunk,
                "embedding": res.embeddings[0],
            })

        col.insert_many(docs)
        print(f"  Saved {len(docs)} chunks into {DB_NAME}.{COLLECTION_NAME}")


if __name__ == "__main__":
    ingest_folder(DOCS_DIR)