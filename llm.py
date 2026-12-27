import os

import ollama
from google import genai
from google.genai import types

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
if LLM_PROVIDER not in {"ollama", "gemini"}:
    raise ValueError("LLM_PROVIDER must be 'ollama' or 'gemini'.")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:12b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

gemini_client = (
    genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    if LLM_PROVIDER == "gemini"
    else None
)


def get_embedding(text: str) -> list[float]:
    if not text.strip():
        raise ValueError("Embedding input must not be empty.")

    if LLM_PROVIDER == "gemini":
        if gemini_client is None:
            raise RuntimeError("Gemini client is not configured.")
        response = gemini_client.models.embed_content(
            model=GEMINI_EMBED_MODEL,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        if not response.embeddings or response.embeddings[0].values is None:
            raise RuntimeError("Gemini returned no embedding.")
        return list(response.embeddings[0].values)

    response = ollama.embed(model=OLLAMA_EMBED_MODEL, input=text)
    if not response.embeddings:
        raise RuntimeError("Ollama returned no embedding.")
    return list(response.embeddings[0])
