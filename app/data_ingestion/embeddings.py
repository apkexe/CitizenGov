"""The contracts in ChromaDB, embedded for semantic search."""
import logging
from functools import cached_property
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from app.config import CHROMA_HOST, CHROMA_PORT, CHROMA_COLLECTION, EMBEDDING_MODEL

logger = logging.getLogger(__name__)

class EmbeddingModelMismatch(RuntimeError):
    """The collection holds vectors from a different embedding model than EMBEDDING_MODEL."""


class VectorStore:
    def __init__(self):
        logger.info(f"Connecting to ChromaDB at {CHROMA_HOST}:{CHROMA_PORT}")
        self.client = chromadb.HttpClient(
            host=CHROMA_HOST, port=CHROMA_PORT, settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(name=CHROMA_COLLECTION)
        self._check_embedding_model()

    def _check_embedding_model(self):
        """Refuse to mix embedding models: their vectors share a dimension but not a meaning."""
        stored = (self.collection.metadata or {}).get("embedding_model")
        if stored == EMBEDDING_MODEL:
            return
        if stored is None and self.collection.count() == 0:
            self.collection.modify(metadata={"embedding_model": EMBEDDING_MODEL})
            return
        raise EmbeddingModelMismatch(
            f"ChromaDB collection '{CHROMA_COLLECTION}' was embedded with "
            f"'{stored or 'an unrecorded model'}', but EMBEDDING_MODEL is '{EMBEDDING_MODEL}'. "
            "Wipe it (docker-compose down -v && docker-compose up -d chromadb) and re-ingest."
        )

    @cached_property
    def encoder(self) -> SentenceTransformer:
        """Loaded on first use, so read-only callers (Watchdog Map, /api/contracts) skip it."""
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        return SentenceTransformer(EMBEDDING_MODEL)

    def ingest_contracts(self, contracts: List[Dict[str, Any]], batch_size: int = 500):
        """Embed and upsert contracts, deduplicated by ID, in batches."""
        if not contracts:
            logger.warning("No contracts to ingest.")
            return

        seen = {}
        for c in contracts:
            seen[str(c["id"])] = c
        contracts = list(seen.values())

        logger.info(f"Ingesting {len(contracts)} contracts into ChromaDB (batch_size={batch_size})...")

        documents = []
        metadatas = []
        ids = []

        for c in contracts:
            text_to_embed = f"Contractor: {c.get('contractor', '')}. Description: {c.get('description', '')} Organization: {c.get('organization', '')}."
            documents.append(text_to_embed)

            # ChromaDB rejects None metadata values, hence the `or` defaults.
            metadatas.append({
                "contractor": c.get("contractor") or "",
                "contractor_afm": c.get("contractor_afm") or "",
                "company_start_date": c.get("company_start_date") or "",
                "company_profiles": c.get("company_profiles") or "",
                "budget": float(c.get("budget") or 0),
                "date": c.get("date") or "",
                "organization": c.get("organization") or "",
                "category": c.get("category") or "",
                "risk_level": c.get("risk_level") or "Low",
                "risk_summary": c.get("risk_summary") or "",
                "risk_score": int(c.get("risk_score") or 0),
                "risk_flags": c.get("risk_flags") or "",
                "risk_reasons": c.get("risk_reasons") or "",
                "amount_warning": c.get("amount_warning") or "",
                **{field: c.get(field) or "" for field in (
                    "decision_type", "cpv", "assignment_type", "unit_ids", "signer_ids", "publish_date",
                    "adam", "related_adas", "related_payment_date", "related_commitment_date", "status", "currency",
                    "signers")},
                "corrected": bool(c.get("corrected")),
            })

            ids.append(str(c["id"]))

        logger.info("Generating embeddings...")
        embeddings = self.encoder.encode(documents, show_progress_bar=True)
        embeddings_list = embeddings.tolist()

        total = len(ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            self.collection.upsert(
                embeddings=embeddings_list[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
                ids=ids[start:end]
            )
            logger.info(f"Upserted batch {start}-{end} of {total}")

        logger.info("Ingestion complete.")

    def existing_ids(self, ids: List[str]) -> set:
        """Return which of the given IDs are already stored."""
        if not ids:
            return set()
        return set(self.collection.get(ids=ids, include=[])["ids"])

    def get_contracts(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Return the stored contracts with these IDs (unknown IDs are skipped)."""
        if not ids:
            return []
        result = self.collection.get(ids=ids, include=["metadatas", "documents"])
        return [
            self._to_contract(doc_id, metadata, document)
            for doc_id, metadata, document in zip(result["ids"], result["metadatas"], result["documents"])
        ]

    def list_contracts(self, limit: Optional[int] = None, page_size: int = 5_000) -> List[Dict[str, Any]]:
        """Stored contracts (all if limit is None), in pages: one large get() exceeds SQLite's variable limit."""
        contracts: List[Dict[str, Any]] = []
        while limit is None or len(contracts) < limit:
            size = page_size if limit is None else min(page_size, limit - len(contracts))
            page = self.collection.get(limit=size, offset=len(contracts), include=["metadatas", "documents"])
            contracts += [self._to_contract(i, m, d) for i, m, d in zip(page["ids"], page["metadatas"], page["documents"])]
            if len(page["ids"]) < size:
                break
        return contracts

    @staticmethod
    def _to_contract(doc_id: str, metadata: dict, document: Optional[str], distance: Optional[float] = None) -> Dict[str, Any]:
        c = dict(metadata or {})
        c["id"] = doc_id
        c["description"] = document.split("Description: ")[-1].split(" Organization:")[0] if document else ""
        if distance is not None:
            c["_distance"] = distance
        return c

    def search_contracts(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """The stored contracts closest in meaning to the query, nearest first."""
        found = self.collection.query(query_embeddings=self.encoder.encode([query]).tolist(), n_results=n_results)
        return [self._to_contract(doc_id, metadata, document, distance) for doc_id, metadata, document, distance
                in zip(found["ids"][0], found["metadatas"][0], found["documents"][0], found["distances"][0])]
