# PolicyLens: one image, two roles (the API or the web app), chosen by POLICYLENS_ROLE at run time.
FROM python:3.12-slim

# uv, copied from its official image (pinned, so every build gets the same tool)
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/

# Run as a normal user (uid 1000), not root: safer, and what Hugging Face Spaces expects.
# The app writes a little at run time (Chroma's SQLite file, the rewrite cache), so it owns /app.
RUN useradd -m -u 1000 user
WORKDIR /app
RUN chown user /app
USER user

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    PATH="/app/.venv/bin:$PATH"

# 1. Dependencies FIRST, in their own layer: rebuilt only when pyproject.toml or uv.lock change.
COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Models, index, data and code (what changes most often goes last)
COPY --chown=user models ./models
COPY --chown=user chroma_db ./chroma_db
COPY --chown=user data ./data
COPY --chown=user *.py start.sh ./
# Files saved on Windows may end lines with \r\n, which breaks a shell script on Linux: strip it.
RUN sed -i 's/\r$//' start.sh

EXPOSE 8000 8501
CMD ["sh", "start.sh"]
