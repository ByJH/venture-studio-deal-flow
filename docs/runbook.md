# Deal Flow Tracker: Runbook

Quick-start and verification steps for local development.

## Prerequisites

- Docker and Docker Compose installed
- Python 3.12+
- Backend virtualenv created at `backend/.venv`

## Start services

```bash
docker compose up -d
cd backend
. .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
```

## Run tests

```bash
cd backend
. .venv/bin/activate
python -m pytest tests/ -v
```

Expected: 85+ tests, all passing.

## Start the app

```bash
cd backend
. .venv/bin/activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open http://localhost:8000 in a browser.

## Manual UI checks

1. **Dashboard loads clean**: no console errors, hero section and deal list visible
2. **Ingest a deal**: paste text in the form, submit. Green feedback card appears with company name, sector, and stage badges.
3. **Deals list updates**: ingested deal shows in the list with badges and formatted date
4. **Pagination**: ingest 25+ deals, then verify Previous/Next buttons work and counter updates
5. **Search**: enter a query, results appear with rank numbers and similarity percentages
6. **Empty states**: with no deals, list shows "No deals yet." With no search results, shows "No results found."
7. **Static CSS**: `/static/css/app.css` returns 200 (check Network tab)

## API endpoint checks

```bash
# Health
curl http://localhost:8000/health

# Ingest
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"raw_text":"Acme Corp is a Series A fintech startup."}'

# List deals
curl "http://localhost:8000/deals?limit=5&offset=0"

# Search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"fintech","limit":5}'
```

Verify each returns the `{data: ..., meta: ...}` envelope shape.

## CORS verification

```bash
# Allowed origin (should show access-control-allow-origin header)
curl -I -H "Origin: http://localhost:8000" http://localhost:8000/health

# Disallowed origin (should show no CORS headers)
curl -I -H "Origin: http://evil.com" http://localhost:8000/health
```

## Teardown

```bash
docker compose down
```
