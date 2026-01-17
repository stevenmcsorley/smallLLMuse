# smallLLMuse

Local-first LLM toolkit that runs on small hardware: chat, realtime text analysis, RAG over local files, and lightweight image generation.

## What's inside
- Web UI with tiny chat, realtime analyzer, RAG playground, and image generator.
- Local RAG pipeline using `@xenova/transformers` embeddings + Qdrant.
- Image generation via FastAPI + aMUSEd 256.
- Ollama-backed chat and analysis endpoints.

## Quickstart (Docker)
1. Start services:
   ```bash
   docker compose up --build
   ```
2. Open the UI at `http://localhost:3004`.

Optional: pre-pull the default Ollama model to avoid first-request latency.
```bash
docker exec -it ollama ollama pull qwen2.5:0.5b-instruct
```

## Using RAG
- Add documents to `app/knowledge/` (txt/md/pdf), or upload via `http://localhost:3004/rag.html`.
- Rebuild the index (UI button or `POST /api/rag/rebuild`).
- Ask questions on the RAG page or call `POST /api/rag/query`.

## Services and ports
- `web` (Node/Express): `http://localhost:3004`
- `llm` (Ollama): `http://localhost:11434`
- `imagegen` (FastAPI): `http://localhost:8082`
- `qdrant`: `http://localhost:6333`

## Configuration
Environment variables (set in `docker-compose.yml` or your shell):
- `OLLAMA_URL` (default `http://llm:11434`)
- `OLLAMA_MODEL` (default `qwen2.5:0.5b-instruct`)
- `IMAGEGEN_URL` (default `http://imagegen:8082`)
- `QDRANT_URL` (default `http://qdrant:6333`)
- `RAG_COLLECTION` (default `rag_chunks`)
- `TRANSFORMERS_CACHE` (web container cache path)
- `HF_HOME` (imagegen cache path)

## API quick reference
- `POST /api/chat` — tiny chat and utility tasks.
- `GET /api/analyze?text=...` — SSE stream with JSON analysis.
- `POST /api/image` — generate a 256x256 image (base64 PNG).
- `GET /api/rag/status` — index status.
- `POST /api/rag/rebuild` — rebuild embeddings.
- `POST /api/rag/query` — query the index.
- `POST /api/rag/upload` — upload a file for RAG.
- `GET /api/rag/files` — list ingested files.
- `DELETE /api/rag/files?name=...` — remove a file.

## Sentiment tuning (small models)
The realtime analyzer uses prompt guidance plus a lightweight keyword heuristic to avoid neutral-only outputs on tiny models. If you want to tune behavior without changing model size, adjust the hint word lists in `app/server.js`.

## Repo layout
- `app/` — Express server + static UI.
- `services/imagegen/` — FastAPI image generation service.
- `qdrant-data/` — persisted vector database storage.
- `cache/` — transformers cache for web container.
- `docker-compose.yml` — service orchestration.
