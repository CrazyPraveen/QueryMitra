# OcientAI + Ollama (qwen2.5-coder:3b) in one free Hugging Face Space.
# Build context = repository root. In the Space, this file must sit at the
# repo root as ./Dockerfile (see DEPLOY.md click-by-click).
FROM python:3.12-slim

# Ollama runtime (CPU inference; the 3B Q4 model is ~2 GB)
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates zstd \
    && curl -fsSL https://ollama.com/install.sh | sh \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
COPY deploy/huggingface/entrypoint.sh ./entrypoint.sh
RUN pip install --no-cache-dir . && chmod +x entrypoint.sh && mkdir -p data

# Pull the model at BUILD time so wake-from-sleep does not re-download
# ~2 GB. Trade-off: bigger image / slower first build. If your Space
# build times out, delete this block — entrypoint.sh pulls on first
# boot instead (slower first answer, same result).
RUN ollama serve & \
    for i in $(seq 1 30); do curl -sf http://localhost:11434/api/tags && break; sleep 2; done \
    && ollama pull qwen2.5-coder:3b \
    && pkill ollama || true

ENV OA_LLM_PROVIDER=ollama \
    OA_LLM_BASE_URL=http://localhost:11434 \
    OA_LLM_MODEL=qwen2.5-coder:3b \
    OA_DB_ADAPTER=sqlite \
    OLLAMA_HOST=127.0.0.1:11434
# Optional: set OA_API_KEY as a Space secret to require X-API-Key auth.

EXPOSE 7860
CMD ["./entrypoint.sh"]
