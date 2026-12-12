# LLM VRAM Calculator — small production image
FROM python:3.12-slim

# Non-root user
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

WORKDIR /app

# App code + catalogs + static UI (no third-party deps required)
COPY vram_calculator/ ./vram_calculator/
COPY data/ ./data/
COPY web/ ./web/
COPY pyproject.toml README.md ./

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

USER appuser

EXPOSE 8765

# Bind 0.0.0.0 so the port is reachable from outside the container
CMD ["python", "-m", "vram_calculator", "serve", "--host", "0.0.0.0", "--port", "8765"]
