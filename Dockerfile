FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

EXPOSE 8000
CMD ["/app/.venv/bin/dsm-project", "serve", "--artifact", "/app/artifacts/pga-cut-v1", "--host", "0.0.0.0", "--port", "8000"]
