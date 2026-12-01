# Build context: task1_chatbot
FROM python:3.14-slim-trixie
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir "uv==0.10.5"

# Only the API's runtime dependencies (no data or dev groups).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY src ./src
RUN uv sync --frozen --no-default-groups

ENV EMBEDDER_DIR=/models/bge-base
USER nobody
EXPOSE 8080
CMD ["/app/.venv/bin/uvicorn", "chatbot.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
