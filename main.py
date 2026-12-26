import os
import ollama
import json
import csv
import math
from pymongo import MongoClient
from llm import get_embedding

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")

# 1. Define plain Python functions as tools
def list_files(extension: str = "") -> list[str]:
    """List files in the current directory, optionally filtered by extension (e.g. '.py')."""
    files = [f for f in os.listdir(".") if os.path.isfile(f)]
    if extension:
        files = [f for f in files if f.endswith(extension)]
    return files

def read_text_file(filename: str) -> str:
    """Read and return the contents of a local text file."""
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()[:4000]  # cap length for local context

def calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression (e.g., '4500 * 1.18')."""
    allowed = set("0123456789+-*/(). %")
    if not all(c in allowed for c in expression):
        return "Error: invalid characters"
    return str(eval(expression, {"__builtins__": {}}))

def read_data_file(filename: str, max_rows: int = 10) -> str:
    """Read a local .json or .csv file and return the first few rows or keys."""
    try:
        if filename.endswith(".json"):
            with open(filename, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return json.dumps(data[:max_rows], indent=2)
            return json.dumps(data, indent=2)[:3000]

        elif filename.endswith(".csv"):
            with open(filename, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = [row for _, row in zip(range(max_rows), reader)]
            return json.dumps(rows, indent=2)

        return "Error: Only .json and .csv files are supported."
    except Exception as e:
        return f"Error reading file: {e}"

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

def search_notes(query: str, top_k: int = 3, min_score: float = 0.45) -> str:
    """Semantically search ingested local notes, markdown, and PDFs stored in rag_db.documents."""
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        col = client["rag_db"]["documents"]
        docs = list(col.find({}, {"_id": 0, "source": 1, "text": 1, "embedding": 1}))
        if not docs:
            return "No indexed documents found in rag_db.documents."

        q_vec = get_embedding(query)
        scored = [
            (_cosine_similarity(q_vec, d["embedding"]), d)
            for d in docs
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        matches = [
            f"[{d['source']} | score: {score:.2f}]\n{d['text']}"
            for score, d in scored[:top_k]
            if score >= min_score
        ]
        if not matches:
            return "No relevant passages found in local notes."
        return "\n\n---\n\n".join(matches)
    except Exception as e:
        return f"RAG search error: {e}"

from playwright.sync_api import sync_playwright

# def fetch_page_title(url: str) -> str:
#     """Open a URL in a headless Chromium browser via Playwright and return its page title."""
#     try:
#         with sync_playwright() as p:
#             browser = p.chromium.launch(headless=True)
#             page = browser.new_page()
#             page.goto(url, timeout=15000)
#             title = page.title()
#             browser.close()
#         return f"Page title: {title}"
#     except Exception as e:
#         return f"Playwright error: {e}"


def find_documents(
    db_name: str,
    collection_name: str,
    filter_query: str = "{}",
    limit: int = 10,
) -> str:
    """Query a MongoDB collection using a JSON filter string (e.g. '{"city": "Pune", "active": true}')."""
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        col = client[db_name][collection_name]
        query = json.loads(filter_query)
        results = list(col.find(query, {"_id": 0}).limit(limit))
        return json.dumps(results, indent=2, default=str)
    except Exception as e:
        return f"Query error: {e}"

TOOLS = {
    "list_files": list_files,
    "read_text_file": read_text_file,
    "calculate": calculate,
    "read_data_file": read_data_file,
    "find_documents": find_documents,
    "search_notes": search_notes,
    # "fetch_page_title": fetch_page_title,
}

HISTORY_FILE = "history.json"

def load_history() -> list[dict]:
    """Load saved conversation messages from disk, or start fresh with a system prompt."""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                return data
        except Exception as e:
            print(f"  [warning] Could not load {HISTORY_FILE}: {e}")

    return [
        {
            "role": "system",
            "content": "You are a concise local assistant. Always use the provided tools when asked about files, math, or MongoDB databases. For MongoDB, call find_documents."
        }
    ]

def save_history(messages: list):
    """Save the conversation list to JSON, converting Ollama Message objects if needed."""
    serializable = []
    for msg in messages:
        if isinstance(msg, dict):
            serializable.append(msg)
        elif hasattr(msg, "model_dump"):
            serializable.append(msg.model_dump(exclude_none=True))
        else:
            serializable.append(dict(msg))

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

# 2. The Agent Loop
def run_agent():
    print("Loaded tools:", list(TOOLS.keys()))
    messages = load_history()
    print(f"Loaded {len(messages) - 1} previous messages. Type 'clear' to reset memory.")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        if user_input.lower() == "clear":
            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)
            messages = load_history()
            print("  [memory cleared]")
            continue

        turn_start = len(messages)
        messages.append({"role": "user", "content": user_input})

        while True:
            try:
                response = ollama.chat(
                    model="gemma4:12b",
                    messages=messages,
                    tools=list(TOOLS.values()),
                )
            except Exception as error:
                del messages[turn_start:]
                print(f"\nError communicating with Ollama: {error}")
                break

            messages.append(response.message)

            if not response.message.tool_calls:
                print(f"\nAI: {response.message.content}")
                save_history(messages)  # <-- save after every completed turn
                break

            for call in response.message.tool_calls:
                fn_name = call.function.name
                args = call.function.arguments
                print(f"  [tool] {fn_name}({args})")

                if fn_name in TOOLS:
                    try:
                        result = TOOLS[fn_name](**args)
                    except Exception as e:
                        result = f"Error: {e}"
                else:
                    result = f"Error: unknown tool {fn_name}"

                messages.append({
                    "role": "tool",
                    "content": str(result),
                })
                print("Loaded tools:", list(TOOLS.keys()))
    messages = load_history()

    # messages = [
    #     {"role": "system", "content": "You are a concise local assistant. Use tools when needed."}
    # ]

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        turn_start = len(messages)
        messages.append({"role": "user", "content": user_input})

        # Keep looping until the model stops requesting tool calls
        while True:
            try:
                print("thinking...")
                response = ollama.chat(
                    model="gemma4:12b",
                    messages=messages,
                    tools=list(TOOLS.values()),
                )
            except Exception as error:
                del messages[turn_start:]
                print(f"\nError communicating with Ollama: {error}")
                break

            messages.append(response.message)

            if not response.message.tool_calls:
                print(f"\nAI: {response.message.content}")
                break

            for call in response.message.tool_calls:
                fn_name = call.function.name
                args = call.function.arguments
                print(f"  [tool] {fn_name}({args})")

                if fn_name in TOOLS:
                    try:
                        result = TOOLS[fn_name](**args)
                    except Exception as e:
                        result = f"Error: {e}"
                else:
                    result = f"Error: unknown tool {fn_name}"

                messages.append({
                    "role": "tool",
                    "content": str(result),
                })

if __name__ == "__main__":
    run_agent()