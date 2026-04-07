"""Unit tests for deal_service logic that does not require a database.

Covers derive_vertical mapping and embedding input construction.
"""

import pytest

from app.schemas.extraction import RelevanceTag
from app.services.deal_service import derive_vertical, _build_embedding_input
from app.schemas.extraction import DealExtraction


class TestDeriveVertical:
    """Verify that relevance tags and sector text map to the correct vertical."""

    @pytest.mark.parametrize(
        "tags, sector, expected",
        [
            ([RelevanceTag.fintech], None, "finance"),
            ([RelevanceTag.insuretech], None, "finance"),
            ([RelevanceTag.real_estate_tech], None, "real_estate"),
            ([RelevanceTag.proptech], None, "real_estate"),
            ([RelevanceTag.hospitality_tech], None, "hospitality"),
            ([RelevanceTag.climate_tech], None, "climate"),
            ([RelevanceTag.b2b_saas], None, "saas"),
            ([RelevanceTag.ai_tools], None, "saas"),
            ([RelevanceTag.marketplace], None, "marketplace"),
            ([RelevanceTag.other], None, "other"),
        ],
    )
    def test_tag_based_mapping(self, tags, sector, expected):
        assert derive_vertical(tags, sector) == expected

    @pytest.mark.parametrize(
        "sector, expected",
        [
            ("Real Estate Analytics", "real_estate"),
            ("PropTech Solutions", "real_estate"),
            ("Financial Services", "finance"),
            ("Insurance Platform", "finance"),
            ("Hospitality Software", "hospitality"),
            ("Travel Booking", "hospitality"),
            ("Climate Solutions", "climate"),
            ("Clean Energy", "climate"),
            ("Marketplace for Goods", "marketplace"),
            ("SaaS Platform", "saas"),
            ("AI Research Tools", "saas"),
            ("Enterprise Software", "saas"),
            ("Pet Food Delivery", "other"),
        ],
    )
    def test_sector_fallback_mapping(self, sector, expected):
        assert derive_vertical([], sector) == expected

    def test_empty_inputs_default_to_other(self):
        assert derive_vertical([], None) == "other"
        assert derive_vertical([], "") == "other"

    def test_tag_takes_priority_over_sector(self):
        # Tag says fintech, sector says real estate. Tag wins.
        result = derive_vertical([RelevanceTag.fintech], "Real Estate Analytics")
        assert result == "finance"


class TestBuildEmbeddingInput:
    def test_builds_from_extraction_fields(self):
        extraction = DealExtraction(
            company_name="Acme",
            sector="Fintech",
            summary="Payments API startup.",
        )
        result = _build_embedding_input(extraction)
        assert "Acme" in result
        assert "Fintech" in result
        assert "Payments API startup." in result

    def test_empty_extraction_returns_empty_string(self):
        extraction = DealExtraction()
        result = _build_embedding_input(extraction)
        assert result == ""
