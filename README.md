# Venture Studio Deal Flow Tracker

Production-minded demo for ingesting unstructured venture opportunities, extracting structured deal data, storing records in PostgreSQL with pgvector, and searching with semantic similarity.

## What This Is

Venture deal flow arrives as messy notes, links, and one-pagers, which makes it hard to triage quickly. This app converts unstructured opportunities into structured records, then enables semantic retrieval over the full pipeline. For a Compound-style studio workflow, each deal is also routed to a studio vertical (`real_estate`, `finance`, `hospitality`, `climate`, `saas`, `marketplace`, or `other`) for portfolio-aware review.

## Prerequisites

- Git
- Docker and Docker Compose plugin
- Python 3.12+ (3.13 works in this repo)

## Clone

```bash
git clone <your-repo-url>
cd venture-studio-deal-flow
```

## Environment Setup

Copy the example env file and update values as needed:

```bash
cp .env.example backend/.env
```

Defaults in `.env.example` work for local development with the compose Postgres service.

### Embedding Cost Note

The default embedding model is `text-embedding-3-small`, which is approximately $0.02 per 1M tokens. At demo scale, embedding spend is typically pennies.

## Start PostgreSQL (Docker Compose)

```bash
docker compose up -d db
docker compose ps
```

## Backend Setup

```bash
cd backend
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run Migrations

```bash
cd backend
. .venv/bin/activate
alembic upgrade head
```

## Run the App

Run FastAPI with Uvicorn from the `backend` directory:

```bash
cd backend
. .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

### Conda Note

If you use Conda instead of `.venv`, run Uvicorn through the active Python interpreter so package resolution stays inside your current environment:

```bash
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Real Extraction Provider (Optional)

For real extraction calls, set these values in `backend/.env`:

- `EXTRACTION_PROVIDER=openai` or `EXTRACTION_PROVIDER=openai_compatible`
- `EXTRACTION_MODEL=<provider-model-name>`
- `EXTRACTION_API_BASE=<provider-base-url>`
- `EXTRACTION_API_KEY=<secret>`
- `EMBEDDING_PROVIDER=auto` (recommended), `openai`, `openai_compatible`, or `mock`
- `EMBEDDING_MODEL=text-embedding-3-small` (1536 dimensions)

Never commit API keys or other secrets.

Embedding behavior:

- `EMBEDDING_PROVIDER=auto` uses the real HTTP embedding provider when `EXTRACTION_API_KEY` is set and falls back to mock otherwise.
- `EMBEDDING_PROVIDER=mock` always uses deterministic local embeddings.
- `EMBEDDING_PROVIDER=openai` or `openai_compatible` requires `EXTRACTION_API_KEY`.

## Vertical Routing and Export

Each deal is assigned a `vertical` at ingest time from extraction tags and sector:

- `real_estate`, `finance`, `hospitality`, `climate`, `saas`, `marketplace`, or `other`

API filters:

- `GET /deals?vertical=finance`
- `POST /search?vertical=saas` or include `"vertical": "saas"` in the JSON body
- Invalid `vertical` or `status` filter values return HTTP `422` with an allowed-values message.

Ingest normalization behavior:

- API responses include `company_url` when extracted or conservatively inferred from a homepage-like `source_url`.
- Unknown stages are stored as `null` instead of the literal string `"Not specified"`.

CSV export:

- `GET /deals/export.csv`
- `GET /deals/export.csv?vertical=real_estate`

## Run Tests

Integration tests require Postgres running first.

```bash
docker compose up -d db
cd backend
. .venv/bin/activate
python -m pytest tests/ -v
```

## Reset Demo Data

Two options for starting fresh. The database has a single `deals` table with no foreign keys, so truncation is straightforward.

**Option A: Truncate the table (keeps the database and schema intact)**

```bash
docker compose exec db psql -U dealflow -d dealflow -c "TRUNCATE deals RESTART IDENTITY;"
```

No need to re-run migrations afterward since the schema is unchanged.

**Option B: Destroy the volume and rebuild (nuclear reset)**

This removes the Postgres data volume entirely. All data is lost.

```bash
docker compose down -v
docker compose up -d db
cd backend && . .venv/bin/activate && alembic upgrade head
```

You must re-run `alembic upgrade head` after this option because the database is recreated from scratch.
