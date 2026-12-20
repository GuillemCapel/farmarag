FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/models

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[models]"

COPY data/drugs.txt ./data/drugs.txt
COPY eval ./eval

# Non-root user
RUN useradd --create-home farmarag && chown -R farmarag /app
USER farmarag

EXPOSE 8000

# First start: download the labels and build the index (cached in the volume afterwards).
CMD ["sh", "-c", "[ -f data/index/chunks.jsonl ] || (farmarag ingest && farmarag index); farmarag serve --host 0.0.0.0 --port 8000"]
