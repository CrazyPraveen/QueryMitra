#!/bin/sh
# OcientAI Space entrypoint: Ollama + sample DB + Run All + serve on 7860.
set -eu
cd /app
mkdir -p data

# 1. Model server (background). Pull model only if the build-time pull
#    was skipped/failed — first boot then takes a few extra minutes.
ollama serve &
for i in $(seq 1 30); do
  curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
  sleep 2
done
if ! ollama list 2>/dev/null | grep -q "qwen2.5-coder:3b"; then
  echo "Pulling qwen2.5-coder:3b (first boot only)..."
  ollama pull qwen2.5-coder:3b || \
    echo "WARN: model pull failed; app will run in degraded/mock fallback"
fi

# 2. Sample database + metadata/glossary/examples on first boot.
#    Free-tier storage is ephemeral, so this re-runs after a restart;
#    the marker file keeps warm restarts fast.
if [ ! -f data/.bootstrapped ]; then
  [ -f data/sample.db ] || ocientai init-sample --db data/sample.db
  ocientai run-all --db data/sample.db || \
    echo "WARN: Run All failed; use the Run All button in the UI"
  touch data/.bootstrapped
fi

# 3. App on the Space port. OA_API_KEY (Space secret) is honoured by
#    the app itself; unset = public demo.
exec ocientai serve --db data/sample.db --host 0.0.0.0 --port 7860
