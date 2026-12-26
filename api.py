
import ollama
import os
import shutil
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
CONV_DB = "rag_db"
CONV_COL = "conversations"

SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are a concise local assistant. Use the provided tools when needed. "
        "For structured user data in MongoDB, use find_documents or check_mongo_collection. "
        "For questions about local notes, docs, or PDFs, use search_notes."
    ),
}

from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from main import HISTORY_FILE
from main import TOOLS
from fastapi import UploadFile, File, HTTPException
from pymongo import MongoClient
from pypdf import PdfReader

DOCS_DIR = "docs"
os.makedirs(DOCS_DIR, exist_ok=True)

app = FastAPI()

ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
).split(",")

# Allow local frontend apps (Angular :4200, Next.js/Vite :3000/:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default"

@app.get("/history")
def get_history(thread_id: str = "default"):
    messages = load_thread(thread_id)
    return [
        {"role": m["role"], "content": m.get("content", "")}
        for m in messages
        if m.get("role") in {"user", "assistant"} and m.get("content")
    ]

@app.post("/clear")
def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    return {"status": "cleared"}

import json
from fastapi.responses import StreamingResponse

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    def event_generator():
        messages = load_thread(req.thread_id)
        is_new_thread = not any(message.get("role") == "user" for message in messages)
        thread_title = req.message.strip()[:80] if is_new_thread else None
        messages.append({"role": "user", "content": req.message})

        while True:
            # First check/execute tool calls, and stream text chunks in the same loop
            stream = ollama.chat(
                model="gemma4:12b",
                messages=messages,
                tools=list(TOOLS.values()),
                stream=True,
            )

            full_content = ""
            tool_calls = []

            for chunk in stream:
                msg = chunk.message
                if msg.tool_calls:
                    tool_calls.extend(msg.tool_calls)
                if msg.content:
                    full_content += msg.content
                    payload = json.dumps({"type": "token", "content": msg.content})
                    yield f"data: {payload}\n\n"

            # Save assistant turn in memory
            assistant_msg = {"role": "assistant", "content": full_content}
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    tc.model_dump() if hasattr(tc, "model_dump") else tc
                    for tc in tool_calls
                ]
            messages.append(assistant_msg)

            # No tool calls -> done! Save history and signal completion
            if not tool_calls:
                save_thread(req.thread_id, messages, title=thread_title)
                yield f"data: {json.dumps({'type': 'done', 'thread_id': req.thread_id})}\n\n"
                break

            # Execute tools and notify the UI immediately
            for call in tool_calls:
                fn_name = call.function.name
                args = call.function.arguments
                tool_event = json.dumps({"type": "tool", "tool": fn_name, "args": args})
                yield f"data: {tool_event}\n\n"

                if fn_name in TOOLS:
                    try:
                        result = TOOLS[fn_name](**args)
                    except Exception as e:
                        result = f"Error: {e}"
                else:
                    result = f"Error: unknown tool {fn_name}"

                messages.append({"role": "tool", "content": str(result)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")

#PDF upload and ingestion endpoints
def _read_uploaded_text(filepath: str) -> str:
    if filepath.lower().endswith(".pdf"):
        reader = PdfReader(filepath)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


@app.post("/ingest")
async def ingest_upload(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith((".txt", ".md", ".pdf")):
        raise HTTPException(status_code=400, detail="Only .txt, .md, and .pdf files are supported.")

    filepath = os.path.join(DOCS_DIR, filename)
    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    raw_text = _read_uploaded_text(filepath)
    chunks = _chunk_text(raw_text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No readable text found in file.")

    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=2000)
    col = client["rag_db"]["documents"]
    col.delete_many({"source": filename})

    docs = []
    for i, chunk in enumerate(chunks):
        res = ollama.embed(model="nomic-embed-text", input=chunk)
        docs.append({
            "source": filename,
            "chunk_index": i,
            "text": chunk,
            "embedding": res.embeddings[0],
        })

    col.insert_many(docs)
    return {"filename": filename, "chunks_indexed": len(docs)}

@app.get("/documents")
def list_documents():
    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=2000)
    col = client["rag_db"]["documents"]
    pipeline = [
        {"$group": {"_id": "$source", "chunks": {"$sum": 1}}},
        {"$sort": {"_id": 1}},
    ]
    return [{"source": d["_id"], "chunks": d["chunks"]} for d in col.aggregate(pipeline)]


@app.delete("/documents/{source}")
def delete_document(source: str):
    safe_name = os.path.basename(source)
    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=2000)
    col = client["rag_db"]["documents"]
    result = col.delete_many({"source": safe_name})

    filepath = os.path.join(DOCS_DIR, safe_name)
    if os.path.exists(filepath):
        os.remove(filepath)

    return {"source": safe_name, "deleted_chunks": result.deleted_count}

def _get_conv_col():
    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=2000)
    return client[CONV_DB][CONV_COL]


def load_thread(thread_id: str) -> list[dict]:
    col = _get_conv_col()
    doc = col.find_one({"thread_id": thread_id})
    if doc and doc.get("messages"):
        return doc["messages"]
    return [SYSTEM_PROMPT]


def save_thread(thread_id: str, messages: list[dict], title: str | None = None):
    col = _get_conv_col()
    now = datetime.now(timezone.utc).isoformat()
    update_fields: dict = {"messages": messages, "updated_at": now}
    if title:
        update_fields["title"] = title

    col.update_one(
        {"thread_id": thread_id},
        {
            "$set": update_fields,
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )

@app.get("/threads")
def list_threads():
    col = _get_conv_col()
    cursor = col.find(
        {}, {"_id": 0, "thread_id": 1, "title": 1, "updated_at": 1}
    ).sort("updated_at", -1)
    return list(cursor)


@app.get("/threads/{thread_id}")
def get_thread(thread_id: str):
    messages = load_thread(thread_id)
    return [
        {"role": m["role"], "content": m.get("content", "")}
        for m in messages
        if m.get("role") in {"user", "assistant"} and m.get("content")
    ]


@app.delete("/threads/{thread_id}")
def delete_thread(thread_id: str):
    col = _get_conv_col()
    col.delete_one({"thread_id": thread_id})
    return {"deleted": thread_id}