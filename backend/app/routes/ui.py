from html import escape
from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.schemas.api import IngestRequest
from app.services.deal_service import (
    InvalidFilterError,
    create_deal,
    list_deals,
    search_deals,
)
from app.services.embedding import EmbeddingProvider, get_embedding_provider
from app.services.extraction import DealExtractionService, ExtractionInputError

router = APIRouter()
PROJECT_ROOT = Path(__file__).resolve().parents[3]
templates = Jinja2Templates(directory=str(PROJECT_ROOT / "templates"))


def _filter_query(vertical: str | None, status: str | None) -> str:
    """Query string for vertical and status only (no pagination). For HTMX filter preservation."""
    params: dict[str, str] = {}
    if vertical and vertical.strip():
        params["vertical"] = vertical.strip()
    if status and status.strip():
        params["status"] = status.strip()
    return urlencode(params)


def _deals_htmx_query(
    limit: int,
    offset: int,
    vertical: str | None,
    status: str | None,
) -> str:
    params: dict[str, str | int] = {"limit": limit, "offset": max(0, offset)}
    if vertical and vertical.strip():
        params["vertical"] = vertical.strip()
    if status and status.strip():
        params["status"] = status.strip()
    return urlencode(params)


def _search_htmx_query(
    q: str,
    limit: int,
    vertical: str | None,
    status: str | None,
) -> str:
    params: dict[str, str | int] = {"q": q.strip(), "limit": limit}
    if vertical and vertical.strip():
        params["vertical"] = vertical.strip()
    if status and status.strip():
        params["status"] = status.strip()
    return urlencode(params)


def _export_query(vertical: str | None, status: str | None) -> str:
    """Query string for GET /deals/export.csv (leading ? not included)."""
    return _filter_query(vertical, status)


@router.get("/", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    vertical: str | None = Query(default=None),
    status: str | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_session),
):
    """Render the dashboard shell with initial deals."""
    limit = 20
    try:
        deals, total = await list_deals(
            session,
            limit=limit,
            offset=offset,
            vertical=vertical,
            status=status,
        )
    except InvalidFilterError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    prev_offset = max(0, offset - limit)
    next_offset = offset + limit
    ctx = {
        "deals": deals,
        "total": total,
        "limit": limit,
        "offset": offset,
        "selected_vertical": vertical or "",
        "selected_status": status or "",
        "active_query": _filter_query(vertical, status),
        "deals_q_prev": _deals_htmx_query(limit, prev_offset, vertical, status),
        "deals_q_next": _deals_htmx_query(limit, next_offset, vertical, status),
        "export_query": _export_query(vertical, status),
    }
    return templates.TemplateResponse(request, "dashboard.html", ctx)


@router.get("/ui/deals", response_class=HTMLResponse)
async def deals_partial(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    vertical: str | None = Query(default=None),
    status: str | None = Query(default=None),
    session: AsyncSession = Depends(get_session),
):
    """Render deal list partial for HTMX refresh."""
    try:
        deals, total = await list_deals(
            session,
            limit=limit,
            offset=offset,
            vertical=vertical,
            status=status,
        )
    except InvalidFilterError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    prev_offset = max(0, offset - limit)
    next_offset = offset + limit
    ctx = {
        "deals": deals,
        "total": total,
        "limit": limit,
        "offset": offset,
        "selected_vertical": vertical or "",
        "selected_status": status or "",
        "active_query": _filter_query(vertical, status),
        "deals_q_prev": _deals_htmx_query(limit, prev_offset, vertical, status),
        "deals_q_next": _deals_htmx_query(limit, next_offset, vertical, status),
        "export_query": _export_query(vertical, status),
    }
    return templates.TemplateResponse(request, "partials/deals_list.html", ctx)


@router.post("/ui/ingest", response_class=HTMLResponse)
async def ingest_partial(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Ingest from form fields and return feedback partial."""
    form = await request.form()
    raw_text = (form.get("raw_text") or "").strip()
    source_url = (form.get("source_url") or "").strip()

    try:
        extractor = DealExtractionService()
        extraction = await extractor.extract(
            raw_text=raw_text or None,
            source_url=source_url or None,
        )
        body = IngestRequest(raw_text=raw_text or None, source_url=source_url or None)
        embedding_provider: EmbeddingProvider = get_embedding_provider()
        outcome = await create_deal(
            session=session,
            extraction=extraction,
            embedding_provider=embedding_provider,
            raw_text=body.raw_text,
            source_url=str(body.source_url) if body.source_url else None,
        )
        deal = outcome.deal

        return templates.TemplateResponse(
            request,
            "partials/ingest_feedback.html",
            {
                "deal": deal,
                "message": f"Ingested {deal.company_name} successfully.",
                "duplicate_warning": outcome.duplicate_warning,
                "duplicate_warning_code": "possible_duplicate"
                if outcome.duplicate_warning
                else None,
            },
        )
    except (ExtractionInputError, HTTPException, ValueError) as exc:
        message = getattr(exc, "detail", str(exc))
        safe_message = escape(str(message))
        return HTMLResponse(
            status_code=422,
            content=(
                "<div class='rounded-xl border border-red-300 bg-red-50 p-4 text-sm text-red-800'>"
                f"Error: {safe_message}</div>"
            ),
        )


@router.get("/ui/search", response_class=HTMLResponse)
async def search_partial(
    request: Request,
    q: str = Query(..., min_length=1),
    limit: int = Query(default=10, ge=1, le=100),
    vertical: str | None = Query(default=None),
    status: str | None = Query(default=None),
    session: AsyncSession = Depends(get_session),
):
    """Render semantic search results for HTMX updates."""
    query = q.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Search query cannot be blank.")

    embedding_provider: EmbeddingProvider = get_embedding_provider()
    query_embedding = await embedding_provider.embed(query)
    try:
        results = await search_deals(
            session,
            query_embedding,
            limit=limit,
            vertical=vertical,
            status=status,
        )
    except InvalidFilterError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    ctx = {
        "query": query,
        "results": results,
        "limit": limit,
        "selected_vertical": vertical or "",
        "selected_status": status or "",
        "active_query": _filter_query(vertical, status),
        "search_htmx_query": _search_htmx_query(query, limit, vertical, status),
    }
    return templates.TemplateResponse(request, "partials/search_results.html", ctx)
