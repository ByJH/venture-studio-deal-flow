from __future__ import annotations

import dataclasses
import math
import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.deal import Deal
from app.schemas.extraction import DealExtraction, RelevanceTag
from app.services.embedding import EmbeddingProvider

VALID_VERTICALS: tuple[str, ...] = (
    "real_estate",
    "finance",
    "hospitality",
    "climate",
    "saas",
    "marketplace",
    "other",
)

VALID_STATUSES: tuple[str, ...] = ("new", "reviewing", "passed")

# Cosine similarity at or above this (1 - distance) triggers a duplicate warning on ingest.
NEAR_DUPLICATE_SIMILARITY_THRESHOLD = 0.9


class InvalidFilterError(ValueError):
    """Raised when a filter value is not a supported enum-like option."""


@dataclasses.dataclass
class CreateDealResult:
    deal: Deal
    duplicate_warning: str | None = None


async def create_deal(
    session: AsyncSession,
    extraction: DealExtraction,
    embedding_provider: EmbeddingProvider,
    raw_text: str | None = None,
    source_url: str | None = None,
) -> CreateDealResult:
    """Persist a new deal from extraction results and generate its embedding."""
    embed_input = _build_embedding_input(extraction)
    embedding = await embedding_provider.embed(embed_input) if embed_input else None
    vertical = derive_vertical(extraction.relevance_tags, extraction.sector)

    duplicate_warning: str | None = None
    if embedding:
        dup, sim = await find_near_duplicate_deal(
            session,
            embedding,
            threshold=NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
        )
        if dup is not None and sim is not None:
            duplicate_warning = (
                f"Possible duplicate of «{dup.company_name}» (~{sim:.0%} similarity)."
            )

    deal = Deal(
        company_name=extraction.company_name or "Unknown",
        company_url=str(extraction.company_url) if extraction.company_url else None,
        sector=extraction.sector,
        vertical=vertical,
        stage=extraction.stage,
        source=source_url,
        summary=extraction.summary or None,
        raw_text=raw_text,
        embedding=embedding,
    )
    session.add(deal)
    await session.commit()
    await session.refresh(deal)
    return CreateDealResult(deal=deal, duplicate_warning=duplicate_warning)


async def find_near_duplicate_deal(
    session: AsyncSession,
    embedding: list[float],
    *,
    threshold: float,
) -> tuple[Deal | None, float | None]:
    """Return the closest existing deal by embedding if similarity meets the threshold."""
    if not embedding:
        return None, None

    distance = Deal.embedding.cosine_distance(embedding).label("distance")
    query = (
        select(Deal, distance)
        .where(Deal.embedding.is_not(None))
        .order_by(distance.asc())
        .limit(1)
    )
    result = await session.execute(query)
    row = result.first()
    if not row:
        return None, None

    deal, dist = row
    similarity = _safe_similarity_from_distance(dist)
    if similarity >= threshold:
        return deal, similarity
    return None, similarity


async def list_deals(
    session: AsyncSession,
    limit: int = 20,
    offset: int = 0,
    vertical: str | None = None,
    status: str | None = None,
) -> tuple[list[Deal], int]:
    """Return paginated deals ordered by newest first, plus total count."""
    count_query = select(func.count(Deal.id))
    deal_query = select(Deal)
    normalized_vertical = _normalize_vertical(vertical)
    if normalized_vertical:
        count_query = count_query.where(Deal.vertical == normalized_vertical)
        deal_query = deal_query.where(Deal.vertical == normalized_vertical)
    normalized_status = _normalize_status(status)
    if normalized_status:
        count_query = count_query.where(Deal.status == normalized_status)
        deal_query = deal_query.where(Deal.status == normalized_status)

    count_result = await session.execute(count_query)
    total = count_result.scalar_one()

    query = deal_query.order_by(Deal.created_at.desc()).limit(limit).offset(offset)
    result = await session.execute(query)
    deals = list(result.scalars().all())
    return deals, total


async def search_deals(
    session: AsyncSession,
    query_embedding: list[float],
    limit: int = 10,
    vertical: str | None = None,
    status: str | None = None,
) -> list[tuple[Deal, float]]:
    """Find deals by cosine similarity against the query embedding.

    Returns (deal, score) pairs sorted by similarity descending.
    Score is 1 - cosine_distance, so higher means more similar.
    """
    distance = Deal.embedding.cosine_distance(query_embedding).label("distance")
    query = select(Deal, distance).where(Deal.embedding.is_not(None))
    normalized_vertical = _normalize_vertical(vertical)
    if normalized_vertical:
        query = query.where(Deal.vertical == normalized_vertical)
    normalized_status = _normalize_status(status)
    if normalized_status:
        query = query.where(Deal.status == normalized_status)
    query = query.order_by(distance).limit(limit)
    result = await session.execute(query)
    rows = result.all()
    # Convert distance to a bounded similarity score for stable ranking.
    return [(deal, _safe_similarity_from_distance(dist)) for deal, dist in rows]


def _safe_similarity_from_distance(distance: float | None) -> float:
    if distance is None:
        return 0.0
    if not math.isfinite(distance):
        return 0.0
    similarity = 1.0 - float(distance)
    return max(0.0, min(1.0, similarity))


def derive_vertical(tags: list[RelevanceTag], sector: str | None) -> str:
    """Map extraction signals to a studio vertical."""
    mapping = {
        RelevanceTag.real_estate_tech: "real_estate",
        RelevanceTag.proptech: "real_estate",
        RelevanceTag.fintech: "finance",
        RelevanceTag.insuretech: "finance",
        RelevanceTag.hospitality_tech: "hospitality",
        RelevanceTag.climate_tech: "climate",
        RelevanceTag.b2b_saas: "saas",
        RelevanceTag.ai_tools: "saas",
        RelevanceTag.marketplace: "marketplace",
        RelevanceTag.other: "other",
    }
    for tag in tags:
        vertical = mapping.get(tag)
        if vertical:
            return vertical

    sector_text = (sector or "").lower()
    if "real estate" in sector_text or "proptech" in sector_text:
        return "real_estate"
    if "fin" in sector_text or "insurance" in sector_text:
        return "finance"
    if "hospital" in sector_text or "travel" in sector_text:
        return "hospitality"
    if "climate" in sector_text or "energy" in sector_text:
        return "climate"
    if "marketplace" in sector_text:
        return "marketplace"
    if "saas" in sector_text or "ai" in sector_text or "software" in sector_text:
        return "saas"
    return "other"


def _build_embedding_input(extraction: DealExtraction) -> str:
    parts = [
        extraction.company_name or "",
        extraction.sector or "",
        extraction.summary or "",
    ]
    content = " | ".join(part.strip() for part in parts if part and part.strip())
    return content.strip()


def _normalize_vertical(vertical: str | None) -> str | None:
    if vertical is None:
        return None
    value = vertical.strip().lower()
    if not value:
        return None
    if value not in VALID_VERTICALS:
        raise InvalidFilterError(
            f"Invalid vertical '{vertical}'. Allowed values: {', '.join(VALID_VERTICALS)}."
        )
    return value


def _normalize_status(status: str | None) -> str | None:
    if status is None:
        return None
    value = status.strip().lower()
    if not value:
        return None
    if value not in VALID_STATUSES:
        raise InvalidFilterError(
            f"Invalid status '{status}'. Allowed values: {', '.join(VALID_STATUSES)}."
        )
    return value
