FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf HOME=/tmp

# The ingest image (GROUPS="--group ingest") adds what task1's scripts import. No image has
# torch: every model is a GGUF file served by llama.cpp.
ARG GROUPS=""
# Dependencies first so code edits do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev $GROUPS --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev $GROUPS

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=10s --start-period=300s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=8)"
CMD ["uvicorn", "story_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
