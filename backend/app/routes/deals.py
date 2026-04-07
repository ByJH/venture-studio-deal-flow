import csv
import io

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.schemas.api import (
    DealListData,
    DealListResponse,
    DealResponse,
    IngestMeta,
    IngestRequest,
    IngestResponse,
    PaginationMeta,
    SearchData,
    SearchMeta,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.services.deal_service import (
    InvalidFilterError,
    create_deal,
    list_deals,
    search_deals,
)
from app.services.embedding import EmbeddingProvider, get_embedding_provider
from app.services.extraction import DealExtractionService, ExtractionInputError

router = APIRouter()


def _deal_to_response(deal) -> DealResponse:
    return DealResponse.model_validate(deal)


@router.post("/ingest", response_model=IngestResponse, status_code=201)
async def ingest_deal(
    body: IngestRequest,
    session: AsyncSession = Depends(get_session),
):
    """Ingest raw text or URL, extract structured deal data, and persist."""
    extractor = DealExtractionService()
    try:
        extraction = await extractor.extract(
            raw_text=body.raw_text,
            source_url=str(body.source_url) if body.source_url else None,
        )
    except ExtractionInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    embedding_provider: EmbeddingProvider = get_embedding_provider()
    outcome = await create_deal(
        session=session,
        extraction=extraction,
        embedding_provider=embedding_provider,
        raw_text=body.raw_text,
        source_url=str(body.source_url) if body.source_url else None,
    )
    extraction_input = "raw_text and source_url"
    if body.raw_text and not body.source_url:
        extraction_input = "raw_text"
    if body.source_url and not body.raw_text:
        extraction_input = "source_url"

    return IngestResponse(
        data=_deal_to_response(outcome.deal),
        meta=IngestMeta(
            extraction_input=extraction_input,
            duplicate_warning=outcome.duplicate_warning,
        ),
    )


@router.get("/deals", response_model=DealListResponse)
async def get_deals(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    vertical: str | None = Query(default=None),
    status: str | None = Query(default=None),
    session: AsyncSession = Depends(get_session),
):
    """List deals with pagination, newest first."""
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
    deal_responses = [_deal_to_response(d) for d in deals]
    return DealListResponse(
        data=DealListData(deals=deal_responses),
        meta=PaginationMeta(
            total=total,
            limit=limit,
            offset=offset,
            returned=len(deal_responses),
            vertical=vertical,
            status=status,
        ),
    )


@router.post("/search", response_model=SearchResponse)
async def search(
    body: SearchRequest,
    vertical: str | None = Query(default=None),
    status: str | None = Query(default=None),
    session: AsyncSession = Depends(get_session),
):
    """Semantic search across deals using pgvector cosine similarity."""
    requested_vertical = vertical or body.vertical
    requested_status = status or body.status
    embedding_provider: EmbeddingProvider = get_embedding_provider()
    query_embedding = await embedding_provider.embed(body.query)
    try:
        results = await search_deals(
            session,
            query_embedding,
            limit=body.limit,
            vertical=requested_vertical,
            status=requested_status,
        )
    except InvalidFilterError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    search_results = [
        SearchResult(
            deal=_deal_to_response(deal),
            rank=idx,
            similarity_score=round(score, 4),
            cosine_distance=round(1.0 - score, 4),
        )
        for idx, (deal, score) in enumerate(results, start=1)
    ]
    return SearchResponse(
        data=SearchData(results=search_results),
        meta=SearchMeta(
            query=body.query,
            limit=body.limit,
            returned=len(search_results),
            vertical=requested_vertical,
            status=requested_status,
        ),
    )


@router.get("/deals/export.csv")
async def export_deals_csv(
    vertical: str | None = Query(default=None),
    status: str | None = Query(default=None),
    session: AsyncSession = Depends(get_session),
):
    """Export deals as CSV, optionally filtered by studio vertical and status."""
    try:
        deals, _ = await list_deals(
            session=session,
            limit=10_000,
            offset=0,
            vertical=vertical,
            status=status,
        )
    except InvalidFilterError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "company_name",
            "sector",
            "vertical",
            "status",
            "stage",
            "summary",
            "source",
            "created_at",
        ]
    )
    for deal in deals:
        writer.writerow(
            [
                deal.company_name,
                deal.sector or "",
                deal.vertical or "",
                deal.status,
                deal.stage or "",
                deal.summary or "",
                deal.source or "",
                deal.created_at.isoformat() if deal.created_at else "",
            ]
        )

    output.seek(0)
    parts = []
    if vertical:
        parts.append(vertical)
    if status:
        parts.append(status)
    filename_suffix = f"_{'_'.join(parts)}" if parts else ""
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="deals_export{filename_suffix}.csv"'
        },
    )
