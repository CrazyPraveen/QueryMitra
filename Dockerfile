FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir . && mkdir -p data
EXPOSE 8765
CMD ["querymitra", "serve", "--db", "data/sample.db", "--port", "8765", "--host", "0.0.0.0"]
