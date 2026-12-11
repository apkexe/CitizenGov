# CitizenGov - AI-Powered Public Procurement Watchdog

CitizenGov is an AI-powered transparency platform that monitors Greek public sector contracts for signs of fraud, waste, and financial irregularities. It ingests procurement data from [Diavgeia](https://diavgeia.gov.gr/), runs automated anomaly detection, performs AI-driven auditing via GPT-5.x on Azure OpenAI, and presents the results through an interactive Streamlit dashboard with a RAG chat interface.

Built for **Netcompany Hackathon Thessaloniki 2026** — Challenge 2: AI-Powered Knowledge Base System.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Diavgeia API Integration](#diavgeia-api-integration)
3. [How the Pipeline Works](#how-the-pipeline-works)
4. [RAG Architecture](#rag-architecture)
5. [Prerequisites](#prerequisites)
6. [Setup Guide](#setup-guide)
7. [Running the Application](#running-the-application)
8. [Data Ingestion](#data-ingestion)
9. [API Reference](#api-reference)
10. [Configuration](#configuration)
11. [Design Decisions](#design-decisions)

---

## Architecture Overview

CitizenGov follows a four-stage pipeline architecture:

```
  Diavgeia API                    Rule Engine              AI Watchdog Agent
  (or n8n workflow)               (anomaly flagging)       (GPT-5.x via Azure OpenAI)
       |                               |                         |
       v                               v                         v
 +-----------+    +-----------+    +-----------+    +----------+    +-------------+
 | Data      | -> | Org ID    | -> | Budget    | -> | LLM      | -> | ChromaDB    |
 | Fetching  |    | Mapping   |    | Threshold |    | Auditing |    | Vector Store|
 +-----------+    +-----------+    +-----------+    +----------+    +-------------+
                                                                         |
                                                                         v
                                                              +--------------------+
                                                              | Streamlit Dashboard |
                                                              | - Hybrid RAG Chat  |
                                                              | - Watchdog Map     |
                                                              +--------------------+
```

**Data layer:** ChromaDB vector database stores contract embeddings alongside structured metadata (budget, risk level, organization, contractor, date). This enables both semantic search and metadata-filtered retrieval through a single store.

**Compute layer:** A FastAPI backend exposes REST endpoints for contract ingestion. An n8n workflow (or standalone scripts) feeds data into the pipeline. The pipeline evaluates rule-based anomaly flags, then escalates suspicious contracts to the LLM (Azure OpenAI by default) for deeper analysis.

**Presentation layer:** A multi-page Streamlit dashboard provides a Hybrid RAG chat interface ("Chat-to-Chart") and a risk monitoring view ("Watchdog Map") with color-coded anomaly tables and Plotly visualizations.

---


## Diavgeia API Integration

CitizenGov integrates with the [Diavgeia OpenData API](https://diavgeia.gov.gr/api/help) — Greece's official public transparency portal where all government decisions are legally required to be published.

### API Endpoints Used

| Endpoint | Purpose |
|---|---|
| `GET /search/advanced.json` | Paginated search with Lucene-style query syntax |
| `GET /luminapi/api/decisions/{ada}` | Full decision details including `documentText` (plain-text body) |
| `GET /organizations/{uid}.json` | Resolve organization UID to human-readable label |

### Query Design

The advanced search query targets **7 Greek Ministries** and decision type **Δ.1 (Σύμβαση / Contract)** — the only type that contains actual contractor names:

```
organizationUid:"{uid}" AND decisionTypeUid:"Δ.1"
```

Each ministry is queried individually with equal limits to ensure balanced representation across all 7.

| Organization UID | Label | English |
|---|---|---|
| `6` | Υπουργείο Εθνικής Άμυνας | Ministry of National Defence |
| `15` | Υπουργείο Οικονομικών | Ministry of Finance |
| `100054486` | Υπουργείο Ψηφιακής Διακυβέρνησης | Ministry of Digital Governance |
| `100054489` | Υπουργείο Προστασίας του Πολίτη | Ministry of Citizen Protection |
| `100054492` | Υπουργείο Εσωτερικών | Ministry of Interior |
| `100056663` | Υπουργείο Μετανάστευσης και Ασύλου | Ministry of Migration and Asylum |
| `100081880` | Υπουργείο Παιδείας, Θρησκευμάτων και Αθλητισμού | Ministry of Education |

| Decision Type | Description | Has Contractor? |
|---|---|---|
| **`Δ.1`** | **ΣΥΜΒΑΣΗ — Contract awards** | **Yes** (`person[].name` + AFM) |
| `Β.1.3` | ΑΝΑΛΗΨΗ ΥΠΟΧΡΕΩΣΗΣ — Budget commitments | No |
| `Β.2.1` | ΕΓΚΡΙΣΗ ΔΑΠΑΝΗΣ — Expenditure approvals | No |

We focus exclusively on **Δ.1** because it is the only decision type that includes the contractor's identity (company name and tax ID / ΑΦΜ). Types Β.1.3 and Β.2.1 are internal budget acts that never specify a contractor, making them unsuitable for procurement fraud analysis.

### Field Extraction from API Response

The Diavgeia API returns decisions with structured metadata. We extract:

| Our Field | Diavgeia Source | Notes |
|---|---|---|
| `id` | `ada` | Unique decision identifier (Αριθμός Διαδικτυακής Ανάρτησης) |
| `description` | `subject` + `documentText` | Subject line; optionally enriched with full decision text via `/luminapi/api/decisions/{ada}` |
| `date` | `issueDate` | Unix timestamp (ms from epoch) |
| `organization` | `organizationId` → lookup | Numeric org ID mapped to ministry label via `ORG_ID_TO_LABEL` dict |
| `budget` | `extraFieldValues.awardAmount.amount` | Contract award amount; fallback to `amountWithTaxes` / `amountWithVAT` |
| `contractor` | `extraFieldValues.person[].name` | Company name from the `person` array (Δ.1 decisions); includes AFM (tax ID) |

**Decision text enrichment:** When `--fetch-text` is used, the fetcher calls `/luminapi/api/decisions/{ada}` for each decision to retrieve the `documentText` field — the plain-text body of the actual decision document. This is appended to the description (first 500 chars) to provide richer context for the AI auditor and RAG search. This adds ~0.2s per decision due to the extra API call.

> **Known limitation:** In practice, most Diavgeia decisions (especially Δ.1 contracts) are uploaded as signed PDF attachments only. The `documentText` field is empty for these decisions, so `--fetch-text` returns no additional text. The `subject` field remains the primary source of description content. Extracting text from the PDF attachments (`documentUrl`) would require downloading and OCR-ing each file, which is outside the scope of this project.

**Organization ID resolution:** The API returns `organizationId` as a numeric string (e.g., `"6114"`), not a human-readable name. We maintain a static mapping (`ORG_ID_TO_LABEL` in `app/data_ingestion/scraper.py`, shared by every entry point) from organization UIDs to Greek labels, derived from the `/organizations/{uid}` endpoint.

### Pagination & Rate Limiting

The Diavgeia API enforces a **180-day window** on `issueDate` queries and caps page sizes at 500 results (1000 for authenticated users). Our fetcher (`scripts/fetch_diavgeia.py`) paginates through results with 0.3s delays between requests to avoid rate limiting, and deduplicates by ADA before storage (the API occasionally returns the same decision across page boundaries).

---

## How the Pipeline Works

### Stage 1: Data Fetching (`app/data_ingestion/scraper.py`, `scripts/fetch_diavgeia.py`)

Contracts enter the system in one of three ways:
- **n8n workflow** — An automated flow queries Diavgeia's advanced search API, then POSTs each contract (with its `organization_id`) to the FastAPI `/api/ingest` endpoint. Contracts already in ChromaDB are skipped, so polling does not pay for repeated audits.
- **Standalone script** — `scripts/fetch_diavgeia.py` replicates the n8n logic in pure Python, useful for bulk ingestion without n8n. Supports `--from-cache` to skip re-fetching and re-auditing.
- **Mock data** — `scripts/ingest.py` loads 10 pre-built contracts from `data/sample_contracts.json` for offline dummy testing.

Each contract is normalized into a standard dict with: `id`, `contractor`, `budget`, `date`, `description`, and `organization`.

### Stage 2: Rule-Based Anomaly Detection (`app/watchdog/rules.py`)

The rule engine flags any contract whose budget exceeds **3x the average of the other contracts in its category** AND is above **EUR 10,000** (to filter out noise from small purchases). The contract itself is left out of the average, so a large outlier cannot hide by inflating its own benchmark.

Categories come from keyword rules in `app/data_ingestion/scraper.py` (`_infer_category`). Matching ignores case and Greek accents (Diavgeia subjects are often ALL CAPS) and only matches at the start of a word, so `αγορ` (purchase) does not match `κατηγορία` and `αγών` (games) does not match `διαγωνισμός` (tender).

Flagged contracts receive `risk_level: "Medium"` and a descriptive `risk_summary` explaining why they were flagged. On the 3,284 cached Diavgeia decisions, the rule engine flags **144 (4.4%)** of contracts for AI review.

**Small batch handling:** When a contract has fewer than 4 other contracts of its category in the same batch (always the case for single contracts arriving via n8n webhooks), there is no meaningful peer average. It is then compared with `BASELINE_AVERAGES`, the mean budget per category over the cached dataset. `POST /api/ingest/batch` evaluates its contracts together, so categories with enough contracts in a batch use their peers.

### Stage 3: AI Auditing (`app/watchdog/agent.py`)

Contracts flagged as "Medium" risk are escalated to the LLM for deeper analysis. The agent:

1. Receives a few-shot prompt (`app/prompts/templates.py`) designed to enforce strict JSON output.
2. Returns a structured risk assessment with `risk_level` (Low/Medium/High) and `risk_summary`.
3. The response is validated through a Pydantic parser (`app/prompts/parser.py`) that strips markdown artifacts, extracts JSON, and validates the schema. On validation failure, it re-asks the LLM up to 2 more times (3 attempts in total), feeding the error details back.

**LLM Provider:** `LLM_PROVIDER` selects `azure` (default), `openai` or `openrouter`. Azure OpenAI needs `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_DEPLOYMENT`; requests go to `{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={AZURE_OPENAI_API_VERSION}`. GPT-5.x deployments accept only the default temperature, so none is sent to Azure (OpenAI and OpenRouter get `LLM_TEMPERATURE`, default 0.1). If the chosen provider is not fully configured, OpenRouter is used when it has a key.

**Demo mode:** If no provider has credentials, the watchdog stores simulated "High risk" audits and the chat shows the retrieved contracts instead of an LLM answer, so the dashboard can be demonstrated without API costs. Do not ingest real data in demo mode: the simulated audits are stored like real ones.

### Stage 4: Vector Storage (`app/data_ingestion/embeddings.py`)

Each contract's text is embedded using the multilingual `paraphrase-multilingual-MiniLM-L12-v2` sentence-transformer model and stored (via upsert) in a ChromaDB collection alongside all metadata fields including `risk_level` and `risk_summary`.

The collection records which model produced its vectors. If `EMBEDDING_MODEL` changes, the app refuses to start against the old vectors (they would have the same 384 dimensions but a different meaning) and tells you to wipe and re-ingest.

**Deduplication & batching:** The Diavgeia API may return the same contract (ADA) across paginated requests. The ingestion layer automatically deduplicates contracts by ID before embedding. Large datasets are upserted in batches of 500 to stay within ChromaDB's request limits.

This enables:
- **Semantic search** — The chat interface finds relevant contracts by meaning, not just keywords.
- **Metadata-filtered search** — Hybrid retrieval combines semantic similarity with structured filters (organization, category, risk level, budget range).
- **Watchdog visualization** — The Watchdog Map retrieves all contracts and renders risk-level-based visualizations.

---

## RAG Architecture

The Chat-to-Chart interface implements a **Hybrid RAG** (Retrieval-Augmented Generation) pipeline specifically designed for semi-structured procurement data. The pipeline has 5 stages:

```
User Query: "Which Defence contracts are high risk?"
         |
         v
  [1. Query Analyzer]   → Extracts: organization="Υπουργείο Εθνικής Άμυνας", risk_level="High"
         |                          semantic_query = the full question
         v
  [2. Hybrid Retriever]  → ChromaDB where_filter={organization, risk_level}
         |                  + semantic search (50 candidates)
         v
  [3. Re-ranker]          → Scores by: similarity + budget relevance + risk relevance
         |                  → Returns top 15
         v
  [4. Context Formatter]  → Structured markdown table (token-efficient)
         |
         v
  [5. LLM Generator]      → Answers with citations to specific contract IDs
         |
         v
  [Response]
```

### 1. Query Analyzer (`app/rag/query_analyzer.py`)

Extracts structured filters from natural language without any LLM calls (zero latency, zero cost). Matching ignores case and Greek accents. Detects:
- **Ministries** — English and Greek keywords at the start of a word (e.g., "finance" → Υπουργείο Οικονομικών, "εσωτερικ" → Υπουργείο Εσωτερικών)
- **Risk levels** — "υψηλού κινδύνου", "suspicious", "flagged" → High; "μεσαίου κινδύνου", "moderate" → Medium; "χαμηλό ρίσκο", "low risk" → Low; a risk question with no level ("παρουσιάζουν κίνδυνο") → High or Medium
- **Budget ranges** — English patterns like "over 100k", "between 50k and 200k", "under €1 million"; numbers may be written the Greek way (`1.250.000`) or the English way (`1,250,000`)

### 2. Hybrid Retriever (`embeddings.py → hybrid_search()`)

Combines ChromaDB metadata `where` filters with semantic search. For example, "decisions from the Ministry of Interior over €100K" becomes:
- `where`: `{"$and": [{"organization": {"$eq": "Υπουργείο Εσωτερικών"}}, {"budget": {"$gte": 100000}}]}`
- Plus semantic search on the query text

If all filters together match nothing, each filter is tried on its own and the results merged; if that also fails, it falls back to pure semantic search.

### 3. Re-ranker (`embeddings.py → rerank_results()`)

After retrieving 50 candidates, scores each by combining:
- **Semantic similarity** — Inverse of ChromaDB L2 distance
- **Budget boost** — If the query mentions money/cost, high-budget contracts get a relevance boost
- **Risk boost** — If the query mentions fraud/risk, high-risk contracts get boosted

Returns the top 15 after re-ranking.

### 4. Context Formatter (`templates.py → format_contracts_as_context()`)

Formats retrieved contracts as a structured markdown table:
```
| ID | Contractor | Budget | Risk | Risk reason | Ministry | Date | Description |
```
This is ~40% more token-efficient than raw text dumps and improves LLM comprehension of tabular data.

### 5. LLM Generator

The RAG system prompt instructs the LLM to:
- Answer ONLY based on the provided context (no hallucination)
- Reference specific contract IDs in claims (verifiable)
- Format budgets with Euro signs and thousand separators
- Explicitly state when data is insufficient to answer

---

### Dashboard Pages

**Home.py — Chat-to-Chart (Hybrid RAG Interface):**
1. User types a natural language question (e.g., "Ποιες συμβάσεις του Υπουργείου Οικονομικών έχουν υψηλό κίνδυνο;" or "Which contracts have the highest risk?").
2. Query Analyzer extracts structured filters + semantic query.
3. Hybrid search retrieves and re-ranks the most relevant contracts.
4. The LLM generates a grounded, citation-backed answer (in demo mode, the retrieved contracts are shown instead).

**Watchdog_Map.py — Risk Monitoring Dashboard:**
- Displays KPI cards: total decisions monitored, High risk flags, Medium risk flags.
- Interactive filters by risk level and ministry.
- Shows a full audit log table with conditional row highlighting (red for High, orange for Medium, green for Low).
- Side-by-side charts: flagged budgets by ministry (bar chart) and overall risk distribution (pie chart).

---

## Prerequisites

1. **Docker Desktop** — Required for ChromaDB (and for running the whole app in containers).
2. **Python 3.11–3.14** (64-bit) — The Docker image uses Python 3.14. Every pinned dependency ships pre-built packages for these versions; Python 3.10 is too old for the pinned numpy and pandas.
3. **An Azure OpenAI deployment** (recommended) — Endpoint, API key and deployment name of a GPT-5.x chat model. Alternatively an OpenAI key, or an OpenRouter key for free models.

---

## Setup Guide

### 1. Clone and enter the project

```powershell
git clone https://github.com/apkexe/CitizenGov
cd CitizenGov
```

### 2. Create and activate a virtual environment

```powershell
# Windows — create (first time only), then activate (every time)
py -3.14-64 -m venv myvenv
.\myvenv\Scripts\Activate.ps1
```

```bash
# macOS / Linux — uv downloads Python 3.14 if it is missing
uv venv --seed -p 3.14 .venv
source .venv/bin/activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Create your `.env` and fill in your API keys:

```powershell
copy .env.example .env
```

Then edit `.env`:

```env
LLM_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com
AZURE_OPENAI_API_KEY=<your key>
AZURE_OPENAI_DEPLOYMENT=<your deployment name>
AZURE_OPENAI_API_VERSION=2025-04-01-preview
```

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | `azure`, `openai` or `openrouter`. | `azure` |
| `AZURE_OPENAI_ENDPOINT` | Your Azure OpenAI resource endpoint. | `""` |
| `AZURE_OPENAI_API_KEY` | Your Azure OpenAI key. | `""` |
| `AZURE_OPENAI_DEPLOYMENT` | The deployment name you chose in Azure (not the model name). | `""` |
| `AZURE_OPENAI_API_VERSION` | Azure OpenAI API version. | `2025-04-01-preview` |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | OpenAI, when `LLM_PROVIDER=openai`. | `""` / `gpt-5.1` |
| `OPENROUTER_API_KEY` / `LLM_MODEL` | OpenRouter, used when the chosen provider is not configured. | `""` / `openai/gpt-oss-120b:free` |
| `CHROMA_HOST` | ChromaDB hostname. `localhost` for local runs; docker-compose sets `chromadb` for the app container. | `localhost` |
| `CHROMA_PORT` | ChromaDB port. | `8000` |
| `CHROMA_COLLECTION` | ChromaDB collection name. | `procurement_contracts` |
| `EMBEDDING_MODEL` | Sentence-transformer model for embeddings. Changing it requires wiping ChromaDB. | `paraphrase-multilingual-MiniLM-L12-v2` |
| `ANOMALY_MULTIPLIER` | Budget anomaly threshold multiplier (e.g., 3.0 = 300%). | `3.0` |
| `LLM_TIMEOUT` | Seconds to wait for an LLM response. | `120` |

### Where the embeddings are stored

ChromaDB runs as the `chromadb` service in `docker-compose.yml` (image `chromadb/chroma:1.5.9`; the server version must match `chromadb-client` in `requirements.txt`). The embeddings and metadata live in the Docker named volume `chroma_store` (shown by `docker volume ls` as `citizengov_chroma_store`), mounted at `/data` in the container. Nothing is written to the repository. The volume survives restarts and `docker-compose down`; only `docker-compose down -v` deletes it.

---

## Running the Application

**With Docker (everything in containers):**

```powershell
docker-compose up --build
```

On first start the app loads the 3,284 cached contracts into ChromaDB, then serves the dashboard on `http://localhost:8501` and the API on `http://localhost:8001`.

**Without Docker for the app:** you need three things running simultaneously: ChromaDB, the FastAPI backend, and the Streamlit dashboard. Each runs in its own terminal.

### Terminal 1: Start ChromaDB (Docker)

```powershell
docker-compose up -d chromadb
```

Wait a few seconds for it to become healthy. Verify with:

```powershell
curl http://localhost:8000/api/v2/heartbeat
```

### Terminal 2: Start the FastAPI Backend

```powershell
.\myvenv\Scripts\Activate.ps1
uvicorn app.api:app --reload --port 8001
```

The `--reload` flag enables hot-reloading: any change to a `.py` file restarts the server automatically. The API will be available at `http://localhost:8001`.

### Terminal 3: Start the Streamlit Dashboard

```powershell
.\myvenv\Scripts\Activate.ps1
python -m streamlit run app/dashboard/Home.py
```

The dashboard opens at `http://localhost:8501`. Use the sidebar to navigate between the Chat-to-Chart home page and the Watchdog Map.

> **Note:** The first time the embedding model is used it is downloaded (~470 MB). This causes an expected delay of some minutes.

---

## Data Ingestion

### Option A: Mock data

Loads 10 sample contracts from `data/sample_contracts.json` — realistic Greek Δ.1 decisions from 7 ministries, including deliberate anomaly test cases (e.g., a €450K website contract awarded to a company founded 5 days prior, and a €15.8M multi-year obligation with no named contractor).

```powershell
python scripts/ingest.py
```

### Option B: Real Diavgeia data — bulk ingestion

Fetches live **Δ.1 (contract) decisions** from the Diavgeia OpenData advanced search API with pagination and runs them through the full pipeline (rules + AI audit + ChromaDB). Only Δ.1 decisions are fetched because they are the only type that includes the contractor's identity.

```powershell
# Fetch 14,000 real contracts (2,000 per ministry), audit flagged ones, store in ChromaDB,
# and save them as the new cache (overwrites scripts/audited_contracts_cache.json)
python scripts/fetch_diavgeia.py --limit 14000 --save-cache

# Same, but also fetch the full decision text for richer RAG context (~0.2s extra per decision). Since Diavgeia's API is not 100% working, during our tests, there was high probability of no text being returned.
python scripts/fetch_diavgeia.py --limit 14000 --fetch-text --save-cache

# Re-ingest from cache (skips re-fetching and re-auditing)
python scripts/fetch_diavgeia.py --from-cache
```

The cache is only written with `--save-cache`, because Docker loads it on first start: a quick test run must not replace it.

Smaller batches for testing:

```powershell
python scripts/fetch_diavgeia.py --limit 50
python scripts/fetch_diavgeia.py --limit 50 --fetch-text
```

Or POST them to the running FastAPI backend (same as n8n would):

```powershell
python scripts/fetch_diavgeia.py --mode api --limit 50
```

**Repair script:** If organization or metadata needs fixing without re-auditing. It looks up every cached decision on Diavgeia (~15 minutes for 3,284); `--offline` only recomputes categories:
```powershell
python scripts/repair_cache.py --reingest
python scripts/repair_cache.py --offline
```

### Option C: n8n workflow (automated)

n8n is included as an optional service in `docker-compose.yml` (no Node.js needed):

```powershell
docker-compose --profile n8n up -d
```

1. Open the editor at `http://localhost:5678` and create the local owner account (first visit only).
2. Import the workflow: **Workflows → Import from File → `n8n_flow_CitizenGov.json`**, or from a terminal:
   ```powershell
   docker cp n8n_flow_CitizenGov.json citizengov_n8n:/tmp/flow.json
   docker exec citizengov_n8n n8n import:workflow --input=/tmp/flow.json
   ```
3. Click **Execute workflow** to run it once.

The workflow queries Diavgeia once per ministry, like `scripts/fetch_diavgeia.py`, and fetches the 8 most recent Δ.1 decisions of each of the 7 ministries (56 per run; change `PER_MINISTRY` in the **Monitored Ministries** node). It then POSTs each one (with its `organization_id`) to the API. A single query across all ministries would be dominated by the Ministry of National Defence, which publishes far more decisions than the others. Contracts already stored are skipped, so re-running it only audits new ones. Its 5-minute **Polling Trigger is disabled** in the file; enable it in the editor and activate the workflow to poll automatically (each new flagged contract costs one LLM audit).

The API address comes from the `CITIZENGOV_API_URL` environment variable, which docker-compose sets to `http://app:8000`. An n8n running outside Docker falls back to `http://localhost:8001`. n8n keeps its workflows and history in the `n8n_data` Docker volume.

### Wiping the database

If ChromaDB gets into a bad state or you want to start fresh:

```powershell
docker-compose down -v
docker-compose up -d chromadb
```

The `-v` flag removes the Docker volume, deleting all stored embeddings.

---

## API Reference

The FastAPI backend runs on port **8001** and exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check. Returns `{"status": "ok"}`. |
| `GET` | `/api/contracts` | Lists up to 100 contracts stored in ChromaDB. |
| `POST` | `/api/ingest` | Ingests a single contract (used by n8n). Processes in background. |
| `POST` | `/api/ingest/batch` | Ingests multiple contracts at once, evaluated together. Processes in background. |

Contracts whose ADA is already stored are skipped (no repeated LLM audit).

### POST `/api/ingest` — Request body

```json
{
  "ada": "ΨΩΞΗ46ΜΤΛ6-ΝΔ3",
  "subject": "Σύμβαση για την ανάπτυξη πληροφοριακού συστήματος διαχείρισης ηλεκτρονικών εγγράφων",
  "issue_date": 1771372800000,
  "contractor": "INTRASOFT INTERNATIONAL A.E.",
  "budget": 248000.0,
  "organization_id": "100054486"
}
```

`issue_date` may be Diavgeia's millisecond timestamp (number or string) or a date string. `contractor`, `budget`, `organization` and `organization_id` are optional. `organization_id` (Diavgeia's `organizationId`) is mapped to the ministry name; otherwise `organization` is used as given (default `"Unknown"`).

---

## Configuration

All configuration is centralized in `app/config.py`, which reads from environment variables with sensible defaults. Key settings:

| Setting | Source | Default | Purpose |
|---|---|---|---|
| `LLM_PROVIDER` | `LLM_PROVIDER` env var | `azure` | Which LLM backend to use (`azure`, `openai` or `openrouter`) |
| `ACTIVE_PROVIDER` | Derived | — | The provider actually called: the chosen one if configured, else OpenRouter if it has a key, else none |
| `DEMO_MODE` | Derived | `True` if no provider is configured | Skips LLM calls, returns simulated responses |
| `ANOMALY_MULTIPLIER` | `ANOMALY_MULTIPLIER` env var | `3.0` | How many times above average triggers a flag |
| `CHROMA_COLLECTION` | `CHROMA_COLLECTION` env var | `procurement_contracts` | ChromaDB collection name |
| `LLM_TEMPERATURE` | `LLM_TEMPERATURE` env var | `0.1` | Low temp for deterministic JSON output (not sent to Azure) |
| `LLM_TIMEOUT` | `LLM_TIMEOUT` env var | `120` | Seconds to wait for an LLM response |

---

## RAG Evaluation

The `eval/` directory contains an automated evaluation framework that measures the quality of the RAG pipeline's answers against reference answers.

### Files

| File | Description |
|---|---|
| `eval/questions.csv` | 15 evaluation questions (Greek) with expected answers — covering both quantitative queries (specific contract lookups, risk counts per ministry) and qualitative queries (transparency recommendations, risk pattern analysis). The factual answers are taken from `scripts/audited_contracts_cache.json`. |
| `eval/evaluate_rag.py` | Evaluation script that runs each question through the full RAG pipeline, then uses the configured LLM as an impartial judge to score the answer (1–5) against the reference. Refuses to run in demo mode. |
| `eval/results.csv` | Output: actual RAG answers, scores, and per-question reasoning |

### Running the evaluation

```powershell
python eval/evaluate_rag.py
```

### Results (3,399 contracts, Azure OpenAI, Python 3.14, 2026-12-10)

| Metric | Value |
|---|---|
| **Average Score** | **4.33 / 5** |
| Score 5 (Perfect) | 9 questions |
| Score 4 (Good) | 4 questions |
| Score 3 (Acceptable) | 0 questions |
| Score 2 (Poor) | 2 questions |
| Score 1 (Fail) | 0 questions |

The reference answers in `eval/questions.csv` are taken from the shipped dataset; an earlier score of 3.67/5 was measured against references from a different data snapshot. The two weakest answers: listing all 17 High-risk contracts (the context holds at most 15), and a ministry with no High-risk contracts (the model wrongly said it had no contracts at all).

Note that questions requiring aggregation across the full dataset (totals, counts across all 3,284 contracts) are hard for this design: the RAG window retrieves 50 contracts and re-ranks to 15.

---

## Testing

```powershell
pip install -r requirements-dev.txt
pytest
```

The unit tests cover the query analyzer, categorization, rule baselines, date formatting, the Azure request format, provider selection and the API payload handling. They need no ChromaDB and no LLM.

---

## Design Decisions

### Why Hybrid RAG over naive semantic search?

Our data is **semi-structured**: each contract has structured fields (budget, organization, category, risk level) alongside unstructured text (description). Pure semantic search fails on queries like "show me Ministry of Interior contracts over €100K" because embeddings don't reliably encode numbers, categories, or entity names. Hybrid retrieval — combining ChromaDB metadata `where` filters with semantic search — handles both structured and unstructured queries in a single pass.

### Why ChromaDB as a vector database?

ChromaDB provides a lightweight, self-hosted vector store that runs in a single Docker container. It supports `where` metadata filtering alongside semantic search, which is essential for the hybrid RAG approach. ChromaDB handles both without requiring a separate relational database.

### Why a keyword-based query analyzer instead of an LLM?

The query analyzer uses regex/keyword matching instead of an LLM call. This adds zero latency and zero cost to every chat query. For the structured filters we need (organization names, budget patterns, risk keywords), keyword matching is deterministic and sufficient. Using an LLM to parse queries would add ~1 second latency and ~$0.003 per query for no meaningful accuracy gain on these well-defined patterns.

### Why re-ranking after retrieval?

ChromaDB's L2 distance only measures semantic similarity. But when a user asks about "expensive risky contracts," the most relevant result isn't necessarily the most semantically similar — it's the one that's both semantically relevant AND has high budget AND high risk. Re-ranking with domain-specific boosts (budget relevance, risk relevance) produces better results than pure semantic ranking.

### Why sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`)?

The data and most questions are Greek. The English-only `all-MiniLM-L6-v2` used earlier splits Greek words into single letters, so its vectors carry little meaning: on five Greek queries over the cached contracts ("καύσιμα για οχήματα", "καθαριότητα γραφείων", ...), 2 of its 50 top-10 results were relevant, against 45 of 50 for the multilingual model. The multilingual model runs locally (no API calls), still produces 384-dimensional vectors, and is fast enough on CPU (the 3,284 contracts embed in under a minute).
