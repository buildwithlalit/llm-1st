# Local agent provider configuration

## Local development

Copy `.env.example` to `.env` and run the backend with:

```powershell
uv run --env-file .env uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

The local configuration uses Ollama.

## Production on Render

Set these variables in the backend service's Render Environment settings:

```text
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBED_MODEL=gemini-embedding-001
GEMINI_API_KEY=<set this as a secret in Render>
```

Save the settings and redeploy the backend. Do not commit the Gemini API key or put it in the frontend environment.