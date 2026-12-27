FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir '.[mysql]' && mkdir -p data && python -c "from ocientai.api.server import STATIC; assert STATIC.is_file(), STATIC"
# glibc arenas retain transient peaks; cap them on small instances
ENV MALLOC_ARENA_MAX=2
EXPOSE 8765
# $PORT honoured for Render/Railway/Heroku-style hosts; sample DB +
# Run All on boot so the chatbot answers immediately. Model is external
# here (OA_LLM_* env) or mock — see deploy/huggingface/ for the
# all-in-one free Space with Ollama inside.
CMD ["sh", "-c", "[ -f data/sample.db ] || ocientai init-sample --db data/sample.db; [ -f data/.bootstrapped ] || { ocientai run-all --db data/sample.db; touch data/.bootstrapped; }; exec ocientai serve --db data/sample.db --host 0.0.0.0 --port ${PORT:-8765}"]
