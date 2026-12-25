from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import ollama
import os
from main import HISTORY_FILE

from main import TOOLS, load_history, save_history

app = FastAPI()

# Allow local frontend apps (Angular :4200, Next.js/Vite :3000/:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

@app.get("/history")
def get_history():
    # Return only user/assistant messages (skip system and raw tool payloads)
    messages = load_history()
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
        messages = load_history()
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
                save_history(messages)
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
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