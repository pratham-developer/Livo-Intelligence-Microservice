FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

COPY pyproject.toml AGENTS.md ./
COPY src ./src

RUN pip install --upgrade pip && pip install .

USER appuser

EXPOSE 8000

CMD ["livo-intelligence", "api"]
