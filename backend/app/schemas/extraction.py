from enum import Enum

from pydantic import AnyHttpUrl, BaseModel, Field


class RelevanceTag(str, Enum):
    real_estate_tech = "real_estate_tech"
    fintech = "fintech"
    hospitality_tech = "hospitality_tech"
    proptech = "proptech"
    insuretech = "insuretech"
    marketplace = "marketplace"
    b2b_saas = "b2b_saas"
    ai_tools = "ai_tools"
    climate_tech = "climate_tech"
    other = "other"


class KeyMetrics(BaseModel):
    arr_usd: float | None = Field(
        default=None, description="Estimated annual recurring revenue in USD."
    )
    mrr_usd: float | None = Field(
        default=None, description="Estimated monthly recurring revenue in USD."
    )
    growth_rate_percent: float | None = Field(
        default=None, description="Reported growth rate as a percentage."
    )
    customer_count: int | None = Field(
        default=None, description="Reported paying customer count."
    )
    burn_rate_usd: float | None = Field(
        default=None, description="Estimated monthly burn rate in USD."
    )
    fundraising_target_usd: float | None = Field(
        default=None, description="Fundraise target in USD."
    )
    other_metrics: dict[str, str] = Field(
        default_factory=dict,
        description="Additional free-form metrics normalized to key-value strings.",
    )


class FounderInfo(BaseModel):
    founder_names: list[str] = Field(
        default_factory=list, description="Known founder names."
    )
    team_size: int | None = Field(
        default=None, description="Total team size if explicitly provided."
    )
    notable_background: list[str] = Field(
        default_factory=list,
        description="Brief highlights about founders or core team background.",
    )


class DealExtraction(BaseModel):
    company_name: str | None = Field(
        default=None, description="Official or best-known company name."
    )
    company_url: AnyHttpUrl | None = Field(
        default=None, description="Canonical company homepage URL when known."
    )
    sector: str | None = Field(
        default=None, description="Primary operating sector."
    )
    stage: str | None = Field(
        default=None, description="Fundraising stage or company maturity stage."
    )
    key_metrics: KeyMetrics = Field(
        default_factory=KeyMetrics,
        description="Structured business metrics extracted from the source.",
    )
    founder_info: FounderInfo = Field(
        default_factory=FounderInfo, description="Structured founder and team signals."
    )
    relevance_tags: list[RelevanceTag] = Field(
        default_factory=list,
        description="Venture relevance tags mapped to venture vertical priorities.",
    )
    summary: str = Field(
        default="",
        description="Concise summary for internal triage and partner review.",
    )
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Confidence score from 0 to 1."
    )
    notes: str | None = Field(
        default=None, description="Short notes about uncertainty or missing data."
    )
