# lens-local live demo image: read-only web gallery with real clip-ViT-B-32 search.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/models \
    SENTENCE_TRANSFORMERS_HOME=/app/models \
    PORT=8080

WORKDIR /app

# CPU-only PyTorch wheels keep the image free of multi-GB CUDA libraries.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" "torchvision>=0.17"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[ml]"

COPY demo_photos ./demo_photos
COPY scripts/build_demo_index.py ./scripts/build_demo_index.py

# Pre-bake the CLIP model and the pre-indexed demo database at build time,
# then run fully offline.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('clip-ViT-B-32')" \
    && python scripts/build_demo_index.py --photos /app/demo_photos --db /app/demo.db --profile fast \
    && rm -rf /root/.cache/pip \
    && find /app -name '__pycache__' -type d -prune -exec rm -rf {} +

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Read-only application files owned by root; the server runs as an unprivileged user.
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser \
    && chown -R root:root /app \
    && chmod -R a-w,a+rX /app

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT', '8080'), timeout=4).read()"

CMD ["sh", "-c", "exec lens-local serve --demo --host 0.0.0.0 --port ${PORT:-8080} --db /app/demo.db --demo-dir /app/demo_photos"]
