"""Integration tests for the deals API endpoints.

These tests hit the real Postgres database (no SQLite mocks).
Requires docker-compose db to be running.
"""

import pytest


class TestIngestEndpoint:
    def test_ingest_with_raw_text(self, client):
        response = client.post(
            "/ingest",
            json={"raw_text": "Acme Corp is a Series A fintech startup."},
        )
        assert response.status_code == 201
        data = response.json()
        # Ingest returns { data: { ... }, meta: { extraction_input } }
        assert "data" in data
        assert "meta" in data
        assert "id" in data["data"]
        assert "company_name" in data["data"]
        assert "company_url" in data["data"]
        assert data["data"]["created_at"] is not None
        assert "extraction_input" in data["meta"]

    def test_ingest_empty_body_returns_422(self, client):
        response = client.post("/ingest", json={})
        assert response.status_code == 422

    def test_ingest_blank_text_returns_422(self, client):
        response = client.post("/ingest", json={"raw_text": "   "})
        assert response.status_code == 422

    def test_ingest_unknown_stage_returns_null(self, client):
        response = client.post(
            "/ingest",
            json={"raw_text": "PlainSignal builds analytics software for operators."},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["data"]["stage"] is None

    def test_ingest_with_source_url_infers_company_url(self, client):
        response = client.post(
            "/ingest",
            json={
                "raw_text": "SourceLinkedCo builds workflow software.",
                "source_url": "https://example.com/",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["data"]["source"] == "https://example.com/"
        assert data["data"]["company_url"] in {"https://example.com", "https://example.com/"}


class TestListDealsEndpoint:
    def test_list_deals_returns_paginated(self, client):
        client.post(
            "/ingest",
            json={"raw_text": "BetaHealth is a healthcare AI company."},
        )
        response = client.get("/deals", params={"limit": 5, "offset": 0})
        assert response.status_code == 200
        data = response.json()
        # List returns { data: { deals: [...] }, meta: { total, limit, offset, returned } }
        assert "data" in data
        assert "meta" in data
        assert "deals" in data["data"]
        assert data["meta"]["total"] >= 1
        assert len(data["data"]["deals"]) <= 5
        assert "returned" in data["meta"]

    def test_list_deals_default_params(self, client):
        response = client.get("/deals")
        assert response.status_code == 200
        data = response.json()
        assert data["meta"]["limit"] == 20
        assert data["meta"]["offset"] == 0


class TestSearchEndpoint:
    def test_search_returns_results(self, client):
        client.post(
            "/ingest",
            json={"raw_text": "GammaPay processes payments for restaurants."},
        )
        response = client.post(
            "/search",
            json={"query": "restaurant payments", "limit": 5},
        )
        assert response.status_code == 200
        data = response.json()
        # Search returns { data: { results: [...] }, meta: { query, limit, returned, scoring } }
        assert "data" in data
        assert "meta" in data
        assert "results" in data["data"]
        assert data["meta"]["query"] == "restaurant payments"
        assert "scoring" in data["meta"]
        for result in data["data"]["results"]:
            assert "deal" in result
            assert "rank" in result
            assert "similarity_score" in result
            assert "cosine_distance" in result

    def test_search_empty_query_returns_422(self, client):
        response = client.post("/search", json={"query": ""})
        assert response.status_code == 422

    def test_search_results_include_company_url(self, client):
        """Search result deals should expose the company_url field."""
        client.post(
            "/ingest",
            json={
                "raw_text": "SearchUrlCo builds enterprise search APIs.",
                "source_url": "https://searchurlco.com/",
            },
        )
        response = client.post(
            "/search", json={"query": "enterprise search", "limit": 5}
        )
        assert response.status_code == 200
        results = response.json()["data"]["results"]
        assert len(results) >= 1
        # Every result deal should have the company_url key.
        for result in results:
            assert "company_url" in result["deal"]


class TestCompanyUrlInference:
    def test_deep_path_source_url_does_not_infer_company_url(self, client):
        """Ingest with a multi-segment path should leave company_url null.

        The inference heuristic only treats homepage-like paths (root or
        single clean segment) as company URLs. A deep path like
        /2026/04/06/article-slug has too many segments.
        """
        response = client.post(
            "/ingest",
            json={
                "raw_text": "DeepPathCo raised a seed round for payments.",
                "source_url": "https://example.com/2026/04/06/deeppath-raises-seed",
            },
        )
        assert response.status_code == 201
        assert response.json()["data"]["company_url"] is None

    def test_homepage_source_url_infers_company_url(self, client):
        """Ingest with a real company homepage URL should populate company_url.

        Uses example.com which is always resolvable (RFC 2606) and has a
        homepage-like path.
        """
        response = client.post(
            "/ingest",
            json={
                "raw_text": "HomepageCo is a B2B SaaS startup.",
                "source_url": "https://example.com/",
            },
        )
        assert response.status_code == 201
        company_url = response.json()["data"]["company_url"]
        assert company_url is not None
        assert "example.com" in company_url

    def test_blog_path_source_url_does_not_infer_company_url(self, client):
        """A URL with a blog-like path should not be treated as homepage."""
        response = client.post(
            "/ingest",
            json={
                "raw_text": "BlogPathCo provides workflow tools.",
                "source_url": "https://example.com/blog/product-update-2026",
            },
        )
        assert response.status_code == 201
        assert response.json()["data"]["company_url"] is None

    def test_company_url_appears_on_deals_list(self, client):
        """GET /deals should include company_url in each deal object."""
        response = client.get("/deals", params={"limit": 5})
        assert response.status_code == 200
        deals = response.json()["data"]["deals"]
        assert len(deals) >= 1
        for deal in deals:
            assert "company_url" in deal


class TestStageNormalization:
    def test_ingest_with_stage_keywords(self, client):
        """Deal text mentioning 'Series A' should populate stage correctly."""
        response = client.post(
            "/ingest",
            json={"raw_text": "StageTestCo is raising a Series A for its fintech platform."},
        )
        assert response.status_code == 201
        assert response.json()["data"]["stage"] == "Series A"

    def test_ingest_without_stage_signal_returns_null(self, client):
        """Deal text with no stage keywords should have stage=null, not 'Not specified'."""
        response = client.post(
            "/ingest",
            json={"raw_text": "NoStageHintCo provides analytics dashboards for operators."},
        )
        assert response.status_code == 201
        stage = response.json()["data"]["stage"]
        assert stage is None, f"Expected null stage, got '{stage}'"

    def test_stage_null_does_not_break_deals_list(self, client):
        """Deals with null stage should not cause 500 on list endpoint."""
        client.post(
            "/ingest",
            json={"raw_text": "NullStageCo builds monitoring tools."},
        )
        response = client.get("/deals")
        assert response.status_code == 200
