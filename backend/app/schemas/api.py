import uuid
from datetime import datetime

from pydantic import AnyHttpUrl, BaseModel, Field, field_validator, model_validator

from app.schemas.extraction import DealExtraction


class IngestRequest(BaseModel):
    raw_text: str | None = Field(default=None, description="Raw deal text to extract from.")
    source_url: AnyHttpUrl | None = Field(
        default=None, description="HTTP or HTTPS URL to fetch deal text from."
    )

    @field_validator("raw_text", mode="before")
    @classmethod
    def _normalize_raw_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_non_empty_input(self) -> "IngestRequest":
        if not self.raw_text and not self.source_url:
            raise ValueError("Provide raw_text, source_url, or both.")
        return self


class DealResponse(BaseModel):
    id: uuid.UUID
    company_name: str
    company_url: str | None
    sector: str | None
    vertical: str | None
    status: str
    stage: str | None
    source: str | None
    summary: str | None
    raw_text: str | None
    created_at: datetime
    updated_at: datetime
    extraction: DealExtraction | None = None

    model_config = {"from_attributes": True}


class DealListResponse(BaseModel):
    data: "DealListData"
    meta: "PaginationMeta"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query text.")
    limit: int = Field(default=10, ge=1, le=100)
    vertical: str | None = Field(
        default=None, description="Optional studio vertical filter."
    )
    status: str | None = Field(
        default=None, description="Optional pipeline status filter."
    )

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query must not be blank.")
        return cleaned


class SearchResult(BaseModel):
    deal: DealResponse
    rank: int = Field(ge=1, description="1-based rank for this result.")
    similarity_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Cosine similarity score between 0 and 1, where higher is better.",
    )
    cosine_distance: float = Field(
        ge=0.0,
        le=2.0,
        description="Cosine distance where lower is better and 0 is an exact match.",
    )


class SearchResponse(BaseModel):
    data: "SearchData"
    meta: "SearchMeta"


class IngestResponse(BaseModel):
    data: DealResponse
    meta: "IngestMeta"


class IngestMeta(BaseModel):
    extraction_input: str = Field(
        description="Describes which source fields were used for extraction."
    )
    duplicate_warning: str | None = Field(
        default=None,
        description="Set when a near-duplicate deal may exist (embedding similarity).",
    )


class DealListData(BaseModel):
    deals: list[DealResponse]


class PaginationMeta(BaseModel):
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
    returned: int = Field(ge=0)
    vertical: str | None = None
    status: str | None = None


class SearchData(BaseModel):
    results: list[SearchResult]


class SearchScoringMeta(BaseModel):
    metric: str = Field(default="cosine_similarity")
    higher_is_better: bool = Field(default=True)
    score_range: str = Field(default="0.0 to 1.0")


class SearchMeta(BaseModel):
    query: str
    limit: int = Field(ge=1, le=100)
    returned: int = Field(ge=0)
    vertical: str | None = None
    status: str | None = None
    scoring: SearchScoringMeta = Field(default_factory=SearchScoringMeta)
