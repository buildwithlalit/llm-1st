
import json
import logging
import os
import shutil
import ollama
from google.genai import types
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi import File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from main import HISTORY_FILE, TOOLS
from pydantic import BaseModel
from pymongo import MongoClient
from pypdf import PdfReader
from llm import (
    GEMINI_MODEL,
    LLM_PROVIDER,
    OLLAMA_MODEL,
    gemini_client,
    get_embedding,
)

from datetime import datetime, timezone

logger = logging.getLogger("uvicorn.error")

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
CONV_DB = "rag_db"
CONV_COL = "conversations"

SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are a concise local assistant. Use the provided tools when needed. "
        "For structured user data in MongoDB, use find_documents. "
        "For questions about local notes, docs, or PDFs, use search_notes."
    ),
}

DOCS_DIR = "docs"
os.makedirs(DOCS_DIR, exist_ok=True)

app = FastAPI()

@app.get("/runtime")
def get_runtime():
    model = GEMINI_MODEL if LLM_PROVIDER == "gemini" else OLLAMA_MODEL
    return {"provider": LLM_PROVIDER, "model": model}

ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
).split(",")

# Allow local frontend apps (Angular :4200, Next.js/Vite :3000/:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https://.*\.vercel\.app|http://(localhost|127\.0\.0\.1):3000",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"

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

def _stream_ollama(
    messages: list,
    thread_id: str,
    thread_title: str | None,
):
  while True:
    tool_calls = []
    content_acc = ""

    stream = ollama.chat(
        model=OLLAMA_MODEL,
        messages=messages,
        tools=list(TOOLS.values()),
        stream=True,
    )

    for chunk in stream:
      msg = chunk.message
      if msg.tool_calls:
        tool_calls.extend(msg.tool_calls)
      if msg.content:
        content_acc += msg.content
        yield _sse({"type": "token", "content": msg.content})

    assistant_msg = {"role": "assistant", "content": content_acc}
    if tool_calls:
      assistant_msg["tool_calls"] = [
          tc.model_dump(exclude_none=True)
          if hasattr(tc, "model_dump")
          else {
              "function": {
                  "name": tc.function.name,
                  "arguments": tc.function.arguments,
              }
          }
          for tc in tool_calls
      ]
    messages.append(assistant_msg)

    if not tool_calls:
      break

    for tc in tool_calls:
      fn_name = tc.function.name
      args = tc.function.arguments
      yield _sse({"type": "tool", "tool": fn_name, "args": args})
      try:
        if fn_name not in TOOLS:
          raise KeyError(f"Unknown tool: {fn_name}")
        result = TOOLS[fn_name](**args)
      except Exception as e:
        result = f"Error: {e}"
      messages.append({
          "role": "tool",
          "tool_name": fn_name,
          "content": str(result),
      })

  save_thread(thread_id, messages, title=thread_title)
  yield _sse({"type": "done", "thread_id": thread_id})


def _to_gemini_contents(messages: list) -> list[types.Content]:
  """Convert MongoDB-stored OpenAI/Ollama messages into Gemini Content objects."""
  contents = []
  legacy_tool_calls: dict[str, list[bool]] = {}
  for m in messages:
    role = m.get("role")
    if role == "user":
      contents.append(
          types.Content(
              role="user",
              parts=[types.Part.from_text(text=m.get("content", ""))],
          )
      )
    elif role == "assistant":
      parts = []
      if m.get("content"):
        parts.append(types.Part.from_text(text=m["content"]))
      for tool_call in m.get("tool_calls", []):
        function = tool_call.get("function", {})
        name = function.get("name")
        if name:
          arguments = function.get("arguments", {})
          thought_signature = tool_call.get("thought_signature")
          legacy_tool_calls.setdefault(name, []).append(
              thought_signature is None
          )
          if thought_signature is None:
            parts.append(
                types.Part.from_text(
                    text=(
                        f"Previous tool call {name} with arguments "
                        f"{json.dumps(arguments, default=str)}"
                    )
                )
            )
          else:
            parts.append(
                types.Part(
                    function_call=types.FunctionCall(
                        name=name,
                        args=arguments,
                    ),
                    thought_signature=thought_signature,
                )
            )
      if parts:
        contents.append(types.Content(role="model", parts=parts))
    elif role == "tool":
      tool_name = m.get("tool_name")
      if tool_name:
        pending_calls = legacy_tool_calls.get(tool_name, [])
        is_legacy_call = pending_calls.pop(0) if pending_calls else False
        if is_legacy_call:
          part = types.Part.from_text(
              text=(
                  f"Previous tool result from {tool_name}: "
                  f"{m.get('content', '')}"
              )
          )
        else:
          part = types.Part.from_function_response(
              name=tool_name,
              response={"result": m.get("content", "")},
          )
      else:
        part = types.Part.from_text(
            text=f"Previous tool result: {m.get('content', '')}"
        )
      contents.append(types.Content(role="user", parts=[part]))
  return contents


def _stream_gemini(
    messages: list,
    thread_id: str,
    thread_title: str | None,
):
  if gemini_client is None:
    raise RuntimeError("Gemini provider is selected but no client is configured.")

  contents = _to_gemini_contents(messages)
  config = types.GenerateContentConfig(
      system_instruction=SYSTEM_PROMPT["content"],
      tools=list(TOOLS.values()),
      automatic_function_calling=types.AutomaticFunctionCallingConfig(
          disable=True
      ),
  )

  while True:
    tool_call_parts: list[types.Part] = []
    content_acc = ""

    stream = gemini_client.models.generate_content_stream(
        model=GEMINI_MODEL,
        contents=contents,
        config=config,
    )

    for chunk in stream:
      chunk_has_tool_call = False
      for candidate in chunk.candidates or []:
        if candidate.content and candidate.content.parts:
          for part in candidate.content.parts:
            if part.function_call is not None:
              tool_call_parts.append(part)
              chunk_has_tool_call = True
      if not chunk_has_tool_call and chunk.text:
        content_acc += chunk.text
        yield _sse({"type": "token", "content": chunk.text})

    tool_calls = [
        part.function_call
        for part in tool_call_parts
        if part.function_call is not None
    ]
    assistant_msg = {"role": "assistant", "content": content_acc}
    if not tool_calls:
      messages.append(assistant_msg)
      break

    # Record model's tool call request for Gemini's next turn
    contents.append(
        types.Content(role="model", parts=tool_call_parts)
    )

    assistant_msg["tool_calls"] = []
    for part in tool_call_parts:
      function_call = part.function_call
      if function_call is None:
        continue
      tool_call = {
          "function": {
              "name": function_call.name,
              "arguments": dict(function_call.args or {}),
          }
      }
      if part.thought_signature is not None:
        tool_call["thought_signature"] = part.thought_signature
      assistant_msg["tool_calls"].append(tool_call)
    messages.append(assistant_msg)

    # Execute Python tools and send results back to Gemini + MongoDB
    response_parts = []
    for fc in tool_calls:
      args = dict(fc.args or {})
      yield _sse({"type": "tool", "tool": fc.name, "args": args})
      try:
        result = TOOLS[fc.name](**args)
      except Exception as e:
        result = f"Error: {e}"

      messages.append({
          "role": "tool",
          "tool_name": fc.name,
          "content": str(result),
      })
      response_parts.append(
          types.Part.from_function_response(
              name=fc.name,
              response={"result": str(result)},
          )
      )

    contents.append(types.Content(role="user", parts=response_parts))

  save_thread(thread_id, messages, title=thread_title)
  yield _sse({"type": "done", "thread_id": thread_id})

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    provider_module = "google.genai" if LLM_PROVIDER == "gemini" else "ollama"
    model = GEMINI_MODEL if LLM_PROVIDER == "gemini" else OLLAMA_MODEL
    logger.info(
        "Chat request using provider=%s module=%s model=%s",
        LLM_PROVIDER,
        provider_module,
        model,
    )

    def event_generator():
        messages = load_thread(req.thread_id)
        is_new_thread = not any(
            message.get("role") == "user" for message in messages
        )
        thread_title = req.message.strip()[:80] if is_new_thread else None
        messages.append({"role": "user", "content": req.message})

        if LLM_PROVIDER == "gemini":
            yield from _stream_gemini(
                messages,
                req.thread_id,
                thread_title,
            )
        else:
            yield from _stream_ollama(
                messages,
                req.thread_id,
                thread_title,
            )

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

    docs = []
    for i, chunk in enumerate(chunks):
        docs.append({
            "source": filename,
            "chunk_index": i,
            "text": chunk,
            "embedding": get_embedding(chunk),
        })

    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    col = client["rag_db"]["documents"]
    col.delete_many({"source": filename})
    col.insert_many(docs)
    return {"filename": filename, "chunks_indexed": len(docs)}

@app.get("/documents")
def list_documents():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    col = client["rag_db"]["documents"]
    pipeline = [
        {"$group": {"_id": "$source", "chunks": {"$sum": 1}}},
        {"$sort": {"_id": 1}},
    ]
    return [{"source": d["_id"], "chunks": d["chunks"]} for d in col.aggregate(pipeline)]


@app.delete("/documents/{source}")
def delete_document(source: str):
    safe_name = os.path.basename(source)
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    col = client["rag_db"]["documents"]
    result = col.delete_many({"source": safe_name})

    filepath = os.path.join(DOCS_DIR, safe_name)
    if os.path.exists(filepath):
        os.remove(filepath)

    return {"source": safe_name, "deleted_chunks": result.deleted_count}

def _get_conv_col():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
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