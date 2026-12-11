#!/bin/bash
set -e

echo "============================================"
echo "  CitizenGov - Starting up..."
echo "============================================"

# Wait for ChromaDB to be ready
echo "Waiting for ChromaDB at ${CHROMA_HOST:-chromadb}:${CHROMA_PORT:-8000}..."
until python -c "
import urllib.request
try:
    urllib.request.urlopen('http://${CHROMA_HOST:-chromadb}:${CHROMA_PORT:-8000}/api/v1/heartbeat')
    print('ChromaDB is ready.')
except Exception as e:
    print(f'Not ready: {e}')
    exit(1)
" 2>/dev/null; do
    echo "  ChromaDB not ready yet, retrying in 3s..."
    sleep 3
done

# Check if ChromaDB already has data. VectorStore() also stops startup with a clear
# message if the stored vectors come from a different EMBEDDING_MODEL.
NEEDS_INGEST=$(python -c "
from app.data_ingestion.embeddings import VectorStore
count = VectorStore().collection.count()
print(f'ChromaDB has {count} contracts.')
print('NEEDS_INGEST' if count < 100 else 'READY')
" 2>&1) || { echo "$NEEDS_INGEST"; exit 1; }

echo "$NEEDS_INGEST"

if echo "$NEEDS_INGEST" | grep -q "NEEDS_INGEST"; then
    echo "============================================"
    echo "  First-time setup: Loading contracts..."
    echo "  This takes ~5 minutes (generating embeddings)"
    echo "============================================"
    python scripts/fetch_diavgeia.py --from-cache
    echo "  Ingestion complete!"
else
    echo "  ChromaDB already has data. Skipping ingestion."
fi

echo "============================================"
echo "  Starting services..."
echo "============================================"

# Start FastAPI backend and Streamlit dashboard
uvicorn app.api:app --host 0.0.0.0 --port 8000 &
streamlit run app/dashboard/Home.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false &

# If either service exits, stop the container so Docker restarts it
# (restart: unless-stopped) instead of running on with one service dead.
wait -n
echo "A service exited (status $?). Stopping the container."
exit 1
