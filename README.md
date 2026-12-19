# CitizenGov - AI-Powered Public Procurement Watchdog

CitizenGov is an AI-powered transparency platform that monitors Greek public sector contracts for signs of fraud, waste, and financial irregularities. It ingests procurement data from [Diavgeia](https://diavgeia.gov.gr/), runs automated anomaly detection, performs AI-driven auditing via GPT-5.x on Azure OpenAI, and presents the results through a Streamlit dashboard: a chat that answers with exact queries over all contracts, a risk map, and a view of the officials who sign each vendor's awards.

Built for **Netcompany Hackathon Thessaloniki 2026** — Challenge 2: AI-Powered Knowledge Base System.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Diavgeia API Integration](#diavgeia-api-integration)
3. [How the Pipeline Works](#how-the-pipeline-works)
4. [Chat](#chat)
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
  Diavgeia API          ΓΕΜΗ, Diavgeia          Risk metrics           AI Watchdog Agent
  (or n8n workflow)     (lookups)               (app/risk)             (GPT-5.x via Azure OpenAI)
       |                     |                       |                        |
       v                     v                       v                        v
 +-----------+    +------------------+    +------------------+    +----------+    +-------------+
 | Data      | -> | Enrichment:      | -> | Audit gate:      | -> | LLM      | -> | ChromaDB    |
 | Fetching  |    | companies,       |    | N1 & C4, or A3c; |    | Auditing |    | Vector Store|
 |           |    | signers, links   |    | amount warnings  |    |          |    |             |
 +-----------+    +------------------+    +------------------+    +----------+    +-------------+
                                                                                        |
                                                                                        v
                                                                            +---------------------+
                                                                            | Streamlit Dashboard |
                                                                            | - Chat              |
                                                                            | - Watchdog Map      |
                                                                            | - Relationships     |
                                                                            +---------------------+
```

**Data layer:** ChromaDB stores each contract's embedding with its metadata (amount, risk, ministry, contractor, signers, ΓΕΜΗ profiles, date).

**Compute layer:** A FastAPI backend exposes REST endpoints for contract ingestion. An n8n workflow (or standalone scripts) feeds data into the pipeline. Each new contract is enriched (ΓΕΜΗ, signers, linked decisions), scored by the risk metrics against the whole corpus, and escalated to the LLM (Azure OpenAI by default) when it meets the audit gate.

**Presentation layer:** A Streamlit dashboard: the chat, the risk monitoring view ("Watchdog Map") and the relationships view.

---


## Diavgeia API Integration

CitizenGov integrates with the [Diavgeia OpenData API](https://diavgeia.gov.gr/api/help) — Greece's official public transparency portal where all government decisions are legally required to be published.

### API Endpoints Used

| Endpoint | Purpose |
|---|---|
| `GET /opendata/search/advanced.json` | Paginated search with Lucene-style query syntax |
| `GET /opendata/decisions/{ada}.json` | One decision by its ADA (linked decisions, cache repair) |
| `GET /opendata/signers/{uid}.json` | A signing official: name and position in each unit |
| `GET /opendata/types.json` | The label of each decision type |

### Query Design

CitizenGov monitors **7 Greek Ministries** and the two decision types that award a contract:

| Decision Type | Description | Contractor listed? |
|---|---|---|
| **`Δ.1`** | ΑΝΑΘΕΣΗ ΕΡΓΩΝ / ΠΡΟΜΗΘΕΙΩΝ / ΥΠΗΡΕΣΙΩΝ / ΜΕΛΕΤΩΝ: assignments, mostly direct awards | in about 55% (`person[].name` + ΑΦΜ) |
| **`Δ.2.2`** | ΚΑΤΑΚΥΡΩΣΗ: the award decision at the end of a tender | in about 40% |
| `Β.1.3`, `Β.2.2` | budget commitment, payment finalisation | no; looked up only as decisions linked to an award |

```
organizationUid:"{uid}" AND decisionTypeUid:["Δ.1","Δ.2.2"] AND issueDate:[DT(…) TO DT(…)]
```

Each ministry is queried separately, newest first, in 90-day windows (the API refuses ranges over 180 days),
up to a per-ministry limit. The ministries publish very different volumes (in 2025: Defence ≈ 8,500 awards,
Citizen Protection ≈ 7,900, Finance ≈ 700, Education ≈ 1,100, Interior, Digital Governance and Migration
≈ 200 each), so a cap per ministry gives the most even split the data allows: the large ministries are capped
and the small ones reach back further.

| Organization UID | Label | English |
|---|---|---|
| `6` | Υπουργείο Εθνικής Άμυνας | Ministry of National Defence |
| `15` | Υπουργείο Οικονομικών | Ministry of Finance |
| `100054486` | Υπουργείο Ψηφιακής Διακυβέρνησης | Ministry of Digital Governance |
| `100054489` | Υπουργείο Προστασίας του Πολίτη | Ministry of Citizen Protection |
| `100054492` | Υπουργείο Εσωτερικών | Ministry of Interior |
| `100056663` | Υπουργείο Μετανάστευσης και Ασύλου | Ministry of Migration and Asylum |
| `100081880` | Υπουργείο Παιδείας, Θρησκευμάτων και Αθλητισμού | Ministry of Education |

### Field Extraction from API Response

`parse_decision` (`app/data_ingestion/scraper.py`) is the single parser for every entry point (bulk fetcher,
API, n8n). It reads the fields as the API returns them and fails loudly on anything else.

| Our Field | Diavgeia Source | Notes |
|---|---|---|
| `id` | `ada` | Unique decision identifier (Αριθμός Διαδικτυακής Ανάρτησης) |
| `decision_type` | `decisionTypeId` | `Δ.1` or `Δ.2.2`; a Δ.2.2 award is competitive by definition |
| `description` | `subject` | Subject line |
| `date`, `publish_date` | `issueDate`, `publishTimestamp` | Unix timestamps (ms) |
| `organization` | `organizationId` → `ORG_ID_TO_LABEL` | Ministry label |
| `budget`, `currency` | `extraFieldValues.awardAmount` | Usually VAT-inclusive (gross); null or without `amount` in about 11% |
| `contractor`, `contractor_afm` | `extraFieldValues.person[]` | Names and tax IDs (ΑΦΜ); `person` may be null, empty or, in some older decisions, a single blank object |
| `cpv`, `assignment_type` | `extraFieldValues.cpv`, `assignmentType` | Δ.1 only |
| `unit_ids`, `signer_ids` | `unitIds`, `signerIds` | Issuing unit and signing official |
| `adam` | `extraFieldValues.adam` | ΚΗΜΔΗΣ id, often absent |
| `related_adas` | `extraFieldValues.relatedDecisions` | Linked decisions; their payment (Β.2.2) and commitment (Β.1.3) dates are looked up |
| `corrected`, `status` | `correctedVersionId`, `status` | Corrected versions; revoked decisions are not scored |
| `company_start_date` | ΓΕΜΗ `incorporationDate` | Founding date of the contractor, looked up by ΑΦΜ (see below); the youngest one when several |

> **Known limitation:** most decisions are uploaded as signed PDFs; the subject line is the only text the API returns.

### Contractor profiles (ΓΕΜΗ)

Contractors are looked up in the business registry ΓΕΜΗ through its [open-data API](https://opendata-api.businessportal.gr/opendata/docs/)
(`app/data_ingestion/gemi.py`), by ΑΦΜ, never by name: `GET /companies?afm=…` returns the company with its
owners and board members in one request. Each contract stores its contractors' profiles (`company_profiles`:
founding date, status, legal form, capital, address, persons) and the youngest one's founding date
(`company_start_date`), which the AI auditor is told about.

The API allows **8 requests per minute**; requests are spaced 7.5 seconds apart across the process, so a new
batch from n8n waits about that long per new contractor. It needs `GEMI_API_KEY` in `.env` (from
[opendata.businessportal.gr](https://opendata.businessportal.gr)); without it, no lookups are made. To add the
profiles to contracts already stored, run `python scripts/add_company_profiles.py`: about 12 hours for the
~5,900 contractors, the political leadership's vendors first, and it can be stopped and rerun.

### Signing officials and the relationships page

Every decision names its signing officials (`signerIds`) and issuing units (`unitIds`). At ingestion
`app/data_ingestion/signers.py` looks each official up once and stores, as JSON in `signers`, their name and
their position in the issuing unit (Διοικητής, Γενικός Γραμματέας, Υπουργός, …). For contracts stored before this
field existed, run `python scripts/add_signers.py`.

The relationships page searches Diavgeia for every decision of any type that one official signed and that names
one ΑΦΜ as recipient (`signerUid:"…" AND receiverAFM:"…"`): awards, commitments and payments, including those
not in the database. Without an `issueDate` range the search covers only the last six months, and ranges over
180 days return nothing, so it runs in 180-day windows (`search_decisions`).

**Organization ID resolution:** The API returns `organizationId` as a numeric string (e.g., `"6114"`), not a human-readable name. We maintain a static mapping (`ORG_ID_TO_LABEL` in `app/data_ingestion/scraper.py`, shared by every entry point) from organization UIDs to Greek labels, derived from the `/organizations/{uid}` endpoint.

### Pagination & Rate Limiting

The Diavgeia API returns nothing for `issueDate` ranges over 180 days and caps page sizes at 500 results, so searches run in 180-day windows (`search_decisions` in `app/data_ingestion/scraper.py`), page by page. Single-decision and signer lookups run one at a time with a 0.2s pause (Diavgeia drops connections under bursts), rate-limit responses (HTTP 429) are retried, and only the latest version of each ADA is kept (the search returns both a decision and its corrected version).

---

## How the Pipeline Works

### Stage 1: Data Fetching (`app/data_ingestion/scraper.py`, `scripts/fetch_diavgeia.py`)

Award decisions (Δ.1 and Δ.2.2) enter the system in one of three ways:
- **n8n workflow**: every run fetches the latest awards of each ministry and POSTs the raw decisions, as one batch, to the API's `/api/ingest/decisions`.
- **Bulk fetcher**: `scripts/fetch_diavgeia.py` fetches each ministry's awards up to a per-ministry limit and runs the same pipeline locally.
- **Mock data**: 10 sample contracts from `data/sample_contracts.json` (`fetch_diavgeia.py --mock`).

Every path parses decisions with `parse_decision`, adds the dates of linked payment and commitment decisions, and, when a ΓΕΜΗ key is set, the contractors' founding dates. Contracts already stored are skipped.

### Stage 2: Risk metrics (`app/risk/`)

Each new contract is scored against everything already stored, because most red flags are about
relationships over time: the same supplier winning repeatedly, a project split into pieces, a
supplier's place in the buyer–supplier network.

`app/risk/metrics.py` implements the 59 red-flag metrics of the research report *Procurement fraud
red flag metrics* (themes: procedure, timing, amount, supplier profile, buyer concentration,
network, transparency, collusion). Each scores a contract 1 (fires), 0.5 (weak signal), 0 or
"not applicable", with a reason. Thresholds follow Greek law: the direct-award ceiling is
**€30,000 net = €37,200 gross** for supplies and services and €60,000 / €74,400 for works, and every
threshold metric checks both, because Diavgeia amounts are usually gross (65 awards sit in the
10% just below €37,200 against 4 just above it).

A contract goes to the AI audit (`risk_level: "Medium"`) when either gate fires:

- **Supplier risk**: the supplier is in the innermost core of the buyer–supplier network (N1) and the
  award is an isolation-forest anomaly (C4).
- **Splitting at the ceiling** (A3c): non-competitive awards from one buyer to one supplier for the same
  object within 90 days, each at or below the ceiling and together above it, with at least two just
  below the ceiling: a larger project cut into €30,000 pieces for one vendor.

Both were chosen for precision: see [eval/README.md](eval/README.md). On real fraud labels (sanctioned
Mexican suppliers, years the selection never saw) 47.5% of the contracts the supplier gate flags went to
sanctioned suppliers, 12× the base rate and 7.4× the old "3× the category average" rule it replaces.
Flags and reasons are stored with each contract (`risk_flags`, `risk_reasons`) and given to the AI auditor
as evidence. `scripts/rescore_risk.py` recomputes them for everything stored.

**Amount warnings** (`amount_warning`): an amount that equals a contractor's ΑΦΜ or the contract's CPV code
is an identifier typed into the amount field. Three such awards are in the data (€801,022,970 for 5,468
sandwiches is the supplier's ΑΦΜ; €90,911,200 for cleaning is CPV 90911200). They are kept and flagged: the
Watchdog Map shows the warning, and the chat gives totals with and without them.

### Stage 3: AI Auditing (`app/watchdog/agent.py`)

Contracts escalated by the risk metrics ("Medium") go to the LLM for deeper analysis, with the metrics' reasons as evidence. The agent:

1. Receives a few-shot prompt (`app/prompts/templates.py`) designed to enforce strict JSON output.
2. Returns a structured risk assessment with `risk_level` (Low/Medium/High) and `risk_summary`.
3. The response is validated through a Pydantic parser (`app/prompts/parser.py`) that strips markdown artifacts, extracts JSON, and validates the schema. On validation failure, it re-asks the LLM up to 2 more times (3 attempts in total), feeding the error details back.

**LLM Provider:** `LLM_PROVIDER` selects `azure` (default), `openai` or `openrouter`. Azure OpenAI needs `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_DEPLOYMENT`; requests go to `{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={AZURE_OPENAI_API_VERSION}`. GPT-5.x deployments accept only the default temperature, so none is sent to Azure (OpenAI and OpenRouter get `LLM_TEMPERATURE`, default 0.1). If the chosen provider is not fully configured, OpenRouter is used when it has a key.

**Dropped connections:** a request whose connection drops (reset, timeout) is retried after 5, 15 and 45 seconds, then the error is raised; rate limits (HTTP 429) are waited out.

**Demo mode:** If no provider has credentials, the watchdog stores simulated "High risk" audits and the chat is unavailable, so the dashboard can be demonstrated without API costs. Do not ingest real data in demo mode: the simulated audits are stored like real ones.

### Stage 4: Vector Storage (`app/data_ingestion/embeddings.py`)

Each contract's text is embedded using the multilingual `paraphrase-multilingual-MiniLM-L12-v2` sentence-transformer model and stored (via upsert) in a ChromaDB collection alongside all metadata fields including `risk_level` and `risk_summary`.

The collection records which model produced its vectors. If `EMBEDDING_MODEL` changes, the app refuses to start against the old vectors (they would have the same 384 dimensions but a different meaning) and tells you to wipe and re-ingest.

**Deduplication & batching:** The Diavgeia API may return the same contract (ADA) across paginated requests. The ingestion layer automatically deduplicates contracts by ID before embedding. Large datasets are upserted in batches of 500 to stay within ChromaDB's request limits.

The embeddings serve the chat's topic search (`search_topic`); every other page and operation reads the metadata.

---

## Chat

The model does not read contracts: it calls operations that run on the table of all contracts
(`app/assistant/tools.py`) and answers from their results (`app/assistant/chat.py`, at most 6 rounds of calls):

| Operation | What it does |
|---|---|
| `find_contracts` | count and total of the contracts matching the filters, and the top ones by amount or date |
| `summarize` | the same, grouped: per ministry, contractor (by ΑΦΜ), signing official, risk level, flag, procedure, year or month |
| `get_contracts` | everything about contracts by ΑΔΑ, including the AI audit's reasoning |
| `search_topic` | semantic search for a topic (examples only, it does not count) |

Filters: ministry, risk levels, flag (N1, C4, A3c), contractor name or ΑΦΜ, word stems in the subject, signing
official, political signer, amount and date ranges, procedure, awarded without a tender (the risk metrics'
definition), decision type. The model never writes code or queries; bad arguments come back to it as errors
to correct. Every number is computed, totals also come without amounts flagged as data-entry errors, the page
shows which operations ran, and earlier turns are sent along for follow-up questions.

It replaced a retrieval (RAG) chat, which answered from the 15 most similar contracts and so could not count,
total or rank: see [Chat Evaluation](#chat-evaluation).

### Dashboard Pages

**Home.py — Chat:** a question in natural language (e.g. "Ποιος υπέγραψε τις περισσότερες αναθέσεις του
Υπουργείου Προστασίας του Πολίτη;"), answered with exact queries over all
contracts. See [Chat](#chat).

**Relationships.py — Vendors and the officials who sign their awards:**
- One row per signing official and vendor (ΑΦΜ): awards, total, first and last date, the share of the official's
  awards that went to this vendor, and the share of the vendor's awards this official signed.
- Filters by position (default: the political leadership, i.e. ministers, deputy ministers, general and special
  secretaries), ministry, vendor name or ΑΦΜ, official, and name matches only.
- **Name match:** the official's name in the vendor's name (sole traders and personal companies carry their
  owner's name). Names are compared across case, accents, Latin look-alike letters and the nominative,
  accusative and female forms (ΠΑΠΑΔΟΠΟΥΛΟΣ, Παπαδόπουλο, ΠΑΠΑΔΟΠΟΥΛΟΥ). A surname that is also a first name
  (ΓΕΩΡΓΙΟΥ) counts only with the first name.
- For a selected pair: its awards in the database, every decision of the pair on Diavgeia (live search, up to
  15 years back), and, with a `GEMI_API_KEY`, the vendor's owners and board members compared with the official's
  name, plus the vendor's sister companies (sharing a person in ΓΕΜΗ) that the same official awarded.
- A name match is a lead to check, never a finding: surnames repeat and no public register records kinship.
  `python eval/evaluate_relations.py` measures how often matches occur beyond chance (see `eval/README.md`).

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
| `GEMI_API_KEY` | ΓΕΜΗ open-data API key; enables the contractor founding-date lookup. | `""` |
| `LLM_TIMEOUT` | Seconds to wait for an LLM response. | `120` |

### Where the embeddings are stored

ChromaDB runs as the `chromadb` service in `docker-compose.yml` (image `chromadb/chroma:1.5.9`; the server version must match `chromadb-client` in `requirements.txt`). The embeddings and metadata live in the Docker named volume `chroma_store` (shown by `docker volume ls` as `citizengov_chroma_store`), mounted at `/data` in the container. Nothing is written to the repository. The volume survives restarts and `docker-compose down`; only `docker-compose down -v` deletes it.

---

## Running the Application

**With Docker (everything in containers):**

```powershell
docker-compose up --build
```

On first start the app loads the cached contracts (`scripts/audited_contracts_cache.json.gz`) into ChromaDB, then serves the dashboard on `http://localhost:8501` and the API on `http://localhost:8001`.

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
python scripts/fetch_diavgeia.py --mock
```

### Option B: Real Diavgeia data — bulk ingestion

Fetches each ministry's most recent award decisions (Δ.1 and Δ.2.2) and runs them through the full pipeline
(linked decisions, ΓΕΜΗ, risk metrics, AI audit of escalated contracts, ChromaDB). Audited contracts are stored
in chunks of 200, so a rerun after an interruption continues where it stopped.

```powershell
# The dataset the app ships with: each ministry's latest awards since 2019, at most 11,671 each
# (Defence's last 12 months), saved as raw JSON lines and, afterwards, as the new cache
python scripts/fetch_diavgeia.py --per-ministry 11671 --since 2019-01-01 --raw-out awards.jsonl --save-cache

# Ingest raw decisions saved earlier, without fetching again
python scripts/fetch_diavgeia.py --from-raw awards.jsonl

# Quick test: 8 awards per ministry; or POST them to the running API, as n8n does
python scripts/fetch_diavgeia.py --per-ministry 8
python scripts/fetch_diavgeia.py --per-ministry 8 --mode api

# Re-store the cached contracts (no fetching, no AI audits)
python scripts/fetch_diavgeia.py --from-cache
```

The cache (`scripts/audited_contracts_cache.json.gz`) is what Docker loads on first start. It is only replaced
with `--save-cache`, so a quick test run cannot overwrite it.

**Repair script:** refreshes the cached contracts' fields from Diavgeia without re-auditing (one request per
cached decision); `--offline` only recomputes categories:
```powershell
python scripts/repair_cache.py --reingest
python scripts/repair_cache.py --offline
```

**Risk flags of stored contracts:** after a large load, or when the metrics change, recompute them for everything
stored (no AI calls):
```powershell
python scripts/rescore_risk.py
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

The workflow queries Diavgeia once per ministry, like `scripts/fetch_diavgeia.py`, and fetches the 8 most recent award decisions (Δ.1 and Δ.2.2) of each of the 7 ministries (56 per run; change `PER_MINISTRY` in the **Monitored Ministries** node). The **Collect Decisions** node gathers them into one batch, which is POSTed raw to `/api/ingest/decisions`: the API parses them like the bulk fetcher does and scores them together against the stored history. A single query across all ministries would be dominated by the Ministry of National Defence, which publishes far more decisions than the others. Contracts already stored are skipped, so re-running it only audits new ones. Its 5-minute **Polling Trigger is disabled** in the file; enable it in the editor and activate the workflow to poll automatically (each new flagged contract costs one LLM audit).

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
| `POST` | `/api/ingest/decisions` | Ingests raw Diavgeia award decisions as the search API returns them (used by n8n and `fetch_diavgeia.py --mode api`). Processes in background. |
| `POST` | `/api/ingest` | Ingests a single contract given as the payload below. Processes in background. |
| `POST` | `/api/ingest/batch` | Ingests several such payloads at once, evaluated together. Processes in background. |

Contracts whose ADA is already stored are skipped (no repeated LLM audit).

### POST `/api/ingest` — Request body

```json
{
  "ada": "ΨΩΞΗ46ΜΤΛ6-ΝΔ3",
  "subject": "Σύμβαση για την ανάπτυξη πληροφοριακού συστήματος διαχείρισης ηλεκτρονικών εγγράφων",
  "issue_date": 1771372800000,
  "contractor": "INTRASOFT INTERNATIONAL A.E.",
  "contractor_afm": "094019245",
  "budget": 248000.0,
  "organization_id": "100054486"
}
```

`issue_date` may be Diavgeia's millisecond timestamp (number or string) or a date string. `contractor`, `contractor_afm` (comma-separated tax IDs, used for the ΓΕΜΗ lookup), `budget`, `organization` and `organization_id` are optional. `organization_id` (Diavgeia's `organizationId`) is mapped to the ministry name; otherwise `organization` is used as given (default `"Unknown"`).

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

## Chat Evaluation

The `eval/` directory scores the chat's answers against reference answers, for both engines.

### Files

| File | Description |
|---|---|
| `eval/build_questions.py` | Generates `eval/questions.csv` from the loaded data, so the references stay correct whenever the data changes: high-risk counts and lists, one contract's risk, a ministry without high-risk contracts, splitting, the vendors with most awards without a tender (by ΑΦΜ), the largest contracts, contracts over €1M, a topic count, topic examples, the official who signed most awards, and four explanatory questions. |
| `eval/evaluate_chat.py` | Asks the chat each question, then the configured LLM scores the answer 1–5 against the reference. Results are written as they come, and a run cut short continues where it stopped. Refuses to run in demo mode. |
| `eval/results.csv` | Answers, scores and the judge's reasons. |

### Running the evaluation

```bash
python eval/build_questions.py
python eval/evaluate_chat.py
```

### Results (38,517 contracts, Azure OpenAI, 2026-12-12; 17 questions, two runs each)

The exact-query chat against the retrieval (RAG) chat it replaced:

| Question type | RAG | Exact queries (tools) |
|---|---|---|
| **Average** | **2.00 / 2.12** | **4.71 / 4.53** |
| Counts, rankings, totals, signers (11) | 1.18 | 4.64 |
| One contract by its ΑΔΑ (1) | 5.0 | 4.5 |
| Topic examples: cleaning contracts (1) | 3.0 | 4.0 |
| Explanatory (4) | 3.5 | 4.75 |

RAG answers from the 15 contracts it retrieves, so it cannot count the 231 high-risk contracts, find the largest
of a ministry's thousands of awards, rank vendors or officials; nearly all such questions scored 1. The tool
engine answers them from one or two exact queries, in 4–10 seconds. Its remaining deductions: a tie between two
decisions with the same amount (either is correct), the judge preferring other details than the reference, and
topic counts that depend on the word stem chosen ("καθαρισμ" vs "καθαρισ"; neither catches "καθαριότητα").

Generating the references this way also caught an error in them: the vendors with most awards were counted by
name, but one company is often spelled several ways; they are now counted by ΑΦΜ, as the tools do.

## Testing

```powershell
pip install -r requirements-dev.txt
pytest
```

The unit tests cover parsing Diavgeia decisions, the risk metrics, ΓΕΜΗ, signers and name matching, the
vendor-official pairs, the chat's query operations and tool loop, the query analyzer, the Azure request format
and the API. They need no ChromaDB, no network and no LLM.

---

## Design Decisions

### Why exact queries instead of retrieval (RAG)?

Most questions about procurement data are counts, totals and rankings over thousands of contracts. Retrieval
puts a handful of contracts in front of the model, which then cannot answer them; letting the model choose
among fixed, safe operations over the whole table answers them exactly (4.6/5 against 2.1/5 on the same
questions). Semantic search stays as one operation, for topics.

### Why ChromaDB as a vector database?

ChromaDB provides a lightweight, self-hosted vector store that runs in a single Docker container and keeps each contract's metadata next to its embedding, so no separate database is needed.

### Why sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`)?

The data and most questions are Greek. The English-only `all-MiniLM-L6-v2` used earlier splits Greek words into single letters, so its vectors carry little meaning: on five Greek queries over the cached contracts ("καύσιμα για οχήματα", "καθαριότητα γραφείων", ...), 2 of its 50 top-10 results were relevant, against 45 of 50 for the multilingual model. The multilingual model runs locally (no API calls), still produces 384-dimensional vectors, and is fast enough on CPU (the 3,284 contracts embed in under a minute).
