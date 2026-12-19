# CitizenGov – AI-Powered Public Procurement Watchdog
FROM python:3.14-slim

WORKDIR /app

# Install Python dependencies (cached layer).
# Pre-built wheels only: every pinned package ships one for Python 3.14, so nothing is compiled.
# CPU-only PyTorch first: the default wheels bundle several GB of CUDA libraries the app never uses.
COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary=:all: torch \
        --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
 && pip install --no-cache-dir --only-binary=:all: -r requirements.txt

# Pre-download the embedding model so first startup is faster
# (keep in step with EMBEDDING_MODEL in .env / docker-compose.yml)
ARG EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

# Copy application code
COPY . .

# Make startup script executable
RUN chmod +x scripts/start.sh

# Expose ports: 8501 = Streamlit, 8000 = FastAPI
EXPOSE 8501 8000

ENV PYTHONPATH=/app
ENV PYTHONIOENCODING=utf-8

# Startup: auto-ingest from cache if needed, then run Streamlit + API
CMD ["bash", "scripts/start.sh"]
